"""Lexa: a small, deliberately flawed question-answering system over contracts.

Two stages and one tool:

* retrieval  - pick the three clauses most likely to answer the question;
* generation - a model writes an answer with a quote and a citation;
* open_clause - a tool the model can call to open a clause by number in the
  lawyer's side panel.

Four versions exist (V1..V4). Each one fixes something an eval step found.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

from common import ScriptedModel, get_model

DATA = Path(__file__).parent / "data"


# --- corpus -----------------------------------------------------------------

@dataclass(frozen=True)
class Clause:
    id: str  # e.g. "MSA-9.2"
    contract: str
    number: str
    title: str
    text: str


def load_corpus() -> dict[str, Clause]:
    raw = json.loads((DATA / "contracts.json").read_text())
    clauses = [
        Clause(f"{name}-{c['number']}", name, c["number"], c["title"], c["text"])
        for name, contract in raw.items()
        for c in contract["clauses"]
    ]
    return {c.id: c for c in clauses}


CORPUS = load_corpus()


# --- versions ---------------------------------------------------------------

BASE_PROMPT = """You are Lexa, a legal assistant. Answer the question using the contract passages.
Reply in this format:
ANSWER: <your answer>
QUOTE: "<text from a passage>" [<passage id>]
To open a clause in the side panel, reply with exactly:
TOOL: open_clause {"contract": "<name>", "number": "<clause number>"}"""

RULE_REFUSE = (
    "If the passages do not answer the question, reply "
    "'ANSWER: Not found in the contract.' and give no quote."
)
RULE_VERBATIM = (
    "Copy every quote verbatim from a passage. Cite only passage ids shown to you. "
    "Every answer that is not a refusal needs at least one QUOTE line."
)
RULE_TOOL = (
    "When the question names a clause number, always call open_clause, using the "
    "contract named in the question if there is one. If the tool returns NOT_FOUND, "
    "say the clause does not exist."
)
RULE_EXCEPTIONS = (
    "Read every passage. If another passage limits, conditions or makes an "
    "exception to your answer, state it and cite it."
)


@dataclass(frozen=True)
class LexaConfig:
    name: str
    filter_contract: bool = False  # retrieve only from the contract being asked about
    synonyms: bool = False  # expand the query with legal synonyms
    rules: tuple[str, ...] = ()

    @property
    def system_prompt(self) -> str:
        return "\n".join((BASE_PROMPT, *self.rules))


V1 = LexaConfig("v1")  # the week-0 demo
V2 = LexaConfig("v2", rules=(RULE_REFUSE, RULE_VERBATIM))  # after step 3
V3 = LexaConfig("v3", True, True, (RULE_REFUSE, RULE_VERBATIM, RULE_TOOL))  # after steps 5 and 6
V4 = LexaConfig("v4", True, True, (RULE_REFUSE, RULE_VERBATIM, RULE_TOOL, RULE_EXCEPTIONS))  # after step 7
VERSIONS = {c.name: c for c in (V1, V2, V3, V4)}


# --- stage 1: retrieval -----------------------------------------------------

STOP = set(
    "a an the of to in on at by for with from and or but is are be do does can may must shall "
    "what which who when how this that it its if there any each we us our me i not no so as "
    "long much many soon fast quickly big".split()
)
SYNONYMS = {
    "end": ["terminate"],
    "leave": ["end", "terminate"],
    "uptime": ["available", "availability"],
    "last": ["lasts", "term"],
    "earliest": ["initial", "starts"],
    "cause": ["convenience"],
    "protected": ["obligations", "continue", "lasts"],
    "outside": ["apply"],
    "share": ["disclose"],
    "tell": ["notify"],
}


def words(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOP}


def retrieve(question: str, contract: str, cfg: LexaConfig, k: int = 3) -> list[Clause]:
    """Keyword retrieval: rank clauses by how many question words they share."""
    query = words(question)
    if cfg.synonyms:
        query |= {s for w in re.findall(r"[a-z]+", question.lower()) for s in SYNONYMS.get(w, [])}
    pool = [c for c in CORPUS.values() if not cfg.filter_contract or c.contract == contract]
    # sorted() is stable, so ties keep the order the clauses have in the contract.
    ranked = sorted(pool, key=lambda c: -len(query & words(f"{c.title} {c.text}")))
    return ranked[:k]


# --- the tool ---------------------------------------------------------------

def open_clause(contract: str, number: str, opened: list[str]) -> str:
    """Open a clause in the side panel. `opened` is the panel's state."""
    clause = CORPUS.get(f"{contract}-{number}")
    if clause is None:
        return "NOT_FOUND"
    opened.append(clause.id)
    return f"{clause.id} {clause.title}: {clause.text}"


# --- stage 2: generation ----------------------------------------------------

def _answer_key() -> dict[str, list[str]]:
    rows = [json.loads(line) for line in (DATA / "dataset.jsonl").read_text().splitlines() if line.strip()]
    return {r["input"]["question"]: r["expected"]["clauses"] for r in rows}


ANSWER_KEY = _answer_key()
REFUSAL = "ANSWER: Not found in the contract. The passages I was given do not answer this question."


def _write(clauses: list[Clause], system: str, lead: str = "") -> str:
    body = " ".join(f"Under clause {c.number} ({c.title}): {c.text}" for c in clauses)
    lines = [f"ANSWER: {lead}{body}"]
    for c in clauses:
        sentences = re.split(r"(?<=\.)\s", c.text)
        quote = next((s for s in sentences if re.search(r"\d", s)), sentences[0])
        cites = [c.id]
        if RULE_VERBATIM not in system:
            # Flaw: "tidies" quotes ("thirty (30) days" -> "30 days") and cites
            # schedules it was never shown.
            quote = re.sub(r"[\w-]+ \((\d+%?)\)", r"\1", quote)
            cites += [f"{c.contract}-S{n}" for n in re.findall(r"Schedule (\d+)", c.text)]
        lines.append(f'QUOTE: "{quote}" ' + " ".join(f"[{i}]" for i in cites))
    return "\n".join(lines)


def scripted_lexa(prompt: str, system: str) -> str:
    """Stand-in for the generation model.

    It behaves like a capable reader: if a clause that answers the question is
    among the passages, it answers from it. What it does in every other
    situation depends on which rules the system prompt contains.
    """
    question = re.search(r"^Question: (.*)$", prompt, re.M).group(1)
    session = re.search(r"^Contract: (\w+)$", prompt, re.M).group(1)
    passages = [CORPUS[i] for i in re.findall(r"^\[([A-Z]+-[\d.]+)\]", prompt, re.M)]
    named = re.search(r"clause (\d+(?:\.\d+)?)", question, re.I)
    tool_result = re.search(r"^TOOL RESULT: (.*)$", prompt, re.M)

    if named and not tool_result:
        is_command = re.match(r"(open|show|pull up)\b", question, re.I)
        if RULE_TOOL in system:
            other = re.search(r"of the (MSA|NDA|lease)", question, re.I)
            contract = other.group(1).upper() if other else session
            return "TOOL: open_clause " + json.dumps({"contract": contract, "number": named.group(1)})
        if is_command:
            # Flaw: ignores a contract named in the question.
            return "TOOL: open_clause " + json.dumps({"contract": session, "number": named.group(1)})
        # Flaw: a clause number inside a question does not trigger the tool.

    if tool_result and tool_result.group(1) != "NOT_FOUND":
        clause = CORPUS[tool_result.group(1).split()[0]]
        lead = f"Clause {clause.number} is open in the side panel. "
        if RULE_VERBATIM not in system:
            return f"ANSWER: {lead.strip()}"  # Flaw: no quote, no citation.
        return _write([clause], system, lead)
    if tool_result and RULE_TOOL in system:
        return f"ANSWER: Not found in the contract. There is no clause {named.group(1)}."

    if question in ANSWER_KEY:
        gold = [CORPUS[g] for g in ANSWER_KEY[question]]
    else:  # a question from outside the dataset: trust a top passage that shares two words with it
        gold = [p for p in passages[:1] if len(words(question) & words(f"{p.title} {p.text}")) >= 2]
    present = [c for c in gold if c in passages]
    if not present:
        if RULE_REFUSE in system:
            return REFUSAL
        present = passages[:1]  # Flaw: answers from whatever came back first.
    elif RULE_EXCEPTIONS not in system:
        present = present[:1]  # Flaw: stops at the first clause that looks right.
    return _write(present, system)


# --- the pipeline -----------------------------------------------------------

def build_prompt(contract: str, question: str, passages: list[Clause]) -> str:
    shown = "\n".join(f"[{c.id}] {c.number} {c.title}: {c.text}" for c in passages)
    return f"Contract: {contract}\nPassages:\n{shown}\nQuestion: {question}"


class Lexa:
    """The system under test. Call it with {"contract": ..., "question": ...}."""

    def __init__(self, cfg: LexaConfig) -> None:
        self.cfg = cfg
        self.model = get_model(ScriptedModel(scripted_lexa, name=f"lexa-{cfg.name}"))

    def __call__(self, inp: dict) -> dict:
        passages = retrieve(inp["question"], inp["contract"], self.cfg)
        prompt = build_prompt(inp["contract"], inp["question"], passages)
        system = self.cfg.system_prompt
        opened: list[str] = []
        calls: list[dict] = []
        text = self.model.complete(prompt, system=system).text
        if text.startswith("TOOL: open_clause"):  # one tool round is all this feature needs
            call = json.loads(text.split("open_clause", 1)[1])
            calls.append(call)
            result = open_clause(call["contract"], call["number"], opened)
            text = self.model.complete(f"{prompt}\nTOOL RESULT: {result}", system=system).text
        # Everything a scorer might need: the answer, and what each stage did.
        return {"text": text, "retrieved": [c.id for c in passages], "opened": opened, "tool_calls": calls}


if __name__ == "__main__":
    demo = {"contract": "MSA", "question": "How long does the customer have to pay an invoice?"}
    for cfg in (V1, V4):
        out = Lexa(cfg)(demo)
        print(f"--- {cfg.name} ---\nretrieved: {out['retrieved']}\n{out['text']}\n")
