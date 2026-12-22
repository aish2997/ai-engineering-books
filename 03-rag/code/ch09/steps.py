"""The model steps of chapter 9 and the scripted models that stand in for them.

Each step is a system prompt, a function that builds the user message, and a
function that calls the model and parses the reply. Offline, the model is a
`ScriptedModel` whose behaviour is programmed below to be plausible: it knows
ordinary synonyms, it knows nothing about the fictional companies, and it
makes a few deliberate mistakes that the chapter measures.
"""

from __future__ import annotations

import json
import re
from typing import Any, Sequence

from common import Message, Model, ScriptedModel, ToolSpec, get_model
from ragkit import load_questions

from .search import DATA, load_jsonl

History = Sequence[Sequence[str]]  # [["user", "..."], ["assistant", "..."], ...]

COMPANIES = {"nordholm": "NORD", "vintra": "VNTR", "solvik": "SOLV", "brenna": "BREN", "kaldera": "KALD"}
ORDINAL = {"1": "first", "2": "second", "3": "third", "4": "fourth"}
QUARTER_OF = {name: f"Q{n}" for n, name in ORDINAL.items()}


def _latest(messages: Sequence[Message], marker: str) -> str:
    return str(messages[-1]["content"]).rsplit(marker, 1)[-1].strip()


# --- 1. rewriting -----------------------------------------------------------

REWRITE_SYSTEM = (
    "Rewrite the user's latest message as one standalone search question. Resolve references such as "
    "'it', 'then' and 'the quarter before' from the conversation, expand abbreviations and fix typos. "
    "Do not answer the question and do not add facts that are not in the conversation. "
    "Reply with the question only."
)


def rewrite_prompt(question: str, history: History = ()) -> str:
    turns = "\n".join(f"{role}: {text}" for role, text in history) or "(none)"
    return f"Conversation so far:\n{turns}\n\nLatest message: {question}"


def expand_quarters(text: str) -> str:
    """'Q2 2025' -> 'the second quarter of 2025'."""
    return re.sub(r"\bQ([1-4]) (\d{4})\b", lambda m: f"the {ORDINAL[m.group(1)]} quarter of {m.group(2)}", text)


def scripted_rewriter() -> ScriptedModel:
    """Replays hand-written rewrites for the follow-up and messy sets; otherwise expands 'Q2 2025'.

    One follow-up (f08) is resolved against the wrong company on purpose.
    """
    canned = {
        rewrite_prompt(item["question"], item["history"]): item["scripted_rewrite"]
        for item in load_jsonl("followups.jsonl") + load_jsonl("messy.jsonl")
    }

    def policy(messages: Sequence[Message], system: str, tools: Sequence[ToolSpec]) -> str:
        prompt = str(messages[-1]["content"])
        return canned.get(prompt) or expand_quarters(_latest(messages, "Latest message:"))

    return ScriptedModel(policy, name="rewriter")


def rewrite(model: Model, question: str, history: History = ()) -> str:
    return model.complete(rewrite_prompt(question, history), system=REWRITE_SYSTEM).text.strip()


# --- 2. expansion -----------------------------------------------------------

EXPAND_SYSTEM = (
    "Write up to three alternative phrasings of the search question, one per line, using the words a "
    "company's interim report would use. Keep every name, period and number unchanged."
)

# What the scripted model "knows" about language: ordinary synonyms, the way a
# real model knows them. Nothing here is specific to one report.
THESAURUS: list[tuple[str, list[str]]] = [
    (r"how much did (\w+) sell", [r"what was \1's revenue", r"what were \1's net sales", r"what was \1's turnover"]),
    (r"how big was (\w+)'s workforce", [r"how many employees did \1 have", r"what was \1's headcount", r"how many staff did \1 employ"]),
    (r"at the end of 2025", ["at the end of the fourth quarter of 2025", "at year-end 2025", "in December 2025"]),
    (r"blaze", ["fire", "fire", "accident"]),
    (r"production halted", ["production stopped", "output lost", "operations suspended"]),
    (r"shops", ["stores", "outlets", "branches"]),
    (r"shut", ["close", "closed", "closure"]),
    (r"at the start of the year", ["in the first quarter", "in January", "early in the year"]),
    (r"boss", ["chief executive", "CEO", "managing director"]),
    (r"takes over as", ["will succeed as", "is appointed", "becomes"]),
    (r"payout to shareholders", ["dividend", "dividend per share", "distribution"]),
    (r"suggest", ["propose", "proposes", "recommend"]),
    (r"put up its prices", ["raise its prices", "increase list prices", "price increase"]),
    (r"\bbuy\b", ["acquire", "acquisition", "purchase"]),
    (r"give back to customers", ["refund customers", "pay in service credits", "compensate customers"]),
    (r"downtime", ["outage", "service interruption", "incident"]),
    (r"power output", ["generation", "electricity production", "power generation"]),
    (r"calm weather", ["low wind speeds", "weak wind", "low wind"]),
    (r"long-term electricity contract", ["power purchase agreement", "PPA", "long-term power contract"]),
    (r"impairment", ["write-down", "wrote down the value", "impairment charge"]),
    (r"robotic", ["automated", "automation", "automatic"]),
    (r"walkout", ["strike", "industrial action", "stoppage"]),
    (r"lost sales", ["reduced revenue", "reduced turnover", "lost revenue"]),
    (r"rewards scheme", ["loyalty programme", "loyalty program", "membership programme"]),
    (r"belong to", ["are members of", "have joined", "are enrolled in"]),
    (r"\bdrug\b", ["medicine", "treatment", "product"]),
    (r"won regulatory clearance", ["was approved", "received approval", "was authorised"]),
    (r"pulling", ["recalling", "the recall of", "withdrawing"]),
    (r"contaminated", ["impure", "impurity in", "affected"]),
    (r"manufacturing deal", ["contract manufacturing agreement", "manufacturing contract", "supply agreement"]),
    (r"American", ["US", "United States", "U.S."]),
    (r"lose patent protection", ["see its patent expire", "patent expiry", "loss of exclusivity"]),
    (r"top-selling", ["best-selling", "largest", "leading"]),
]


def scripted_expander() -> ScriptedModel:
    def policy(messages: Sequence[Message], system: str, tools: Sequence[ToolSpec]) -> str:
        question = expand_quarters(_latest(messages, "Question:"))
        variants: list[str] = []
        for i in range(3):
            text = question
            for pattern, alternatives in THESAURUS:
                text = re.sub(pattern, alternatives[i], text, flags=re.I)
            if text != question and text not in variants:
                variants.append(text)
        return "\n".join(variants) or question

    return ScriptedModel(policy, name="expander")


def expand(model: Model, question: str) -> list[str]:
    reply = model.complete(f"Question: {question}", system=EXPAND_SYSTEM).text
    return [line.strip() for line in reply.splitlines() if line.strip()]


# --- 3. HyDE ----------------------------------------------------------------

HYDE_SYSTEM = (
    "Write one or two sentences that could appear in a company's interim report and that would answer "
    "the question. You do not have the report. Invent plausible details where you need them."
)

# The scripted model's guess at each company's gross margin. It has never seen
# the reports, so the guesses are invented, and each one happens to equal the
# figure in a different quarter's report. That collision is the programmed flaw.
MARGIN_GUESS = {"Nordholm": "39.1", "Vintra": "78.5", "Solvik": "50.6", "Brenna": "24.2", "Kaldera": "61.9"}


def scripted_hyde() -> ScriptedModel:
    events = json.loads((DATA / "hyde_events.json").read_text())
    by_question = {q["question"]: events[q["id"]] for q in load_questions() if q["id"] in events}

    def policy(messages: Sequence[Message], system: str, tools: Sequence[ToolSpec]) -> str:
        question = _latest(messages, "Question:")
        if question in by_question:
            return by_question[question]
        if m := re.match(r"What was (\w+)'s gross margin in the (\w+) quarter of (\d{4})\?", question):
            return f"{m.group(1)}'s gross margin for the {m.group(2)} quarter of {m.group(3)} was {MARGIN_GUESS[m.group(1)]} percent."
        if m := re.match(r"How much did (\w+) sell in Q([1-4]) (\d{4})\?", question):
            return (f"{m.group(1)}'s net sales for the {ORDINAL[m.group(2)]} quarter of {m.group(3)} amounted to "
                    "1,250 million, an increase compared with the previous quarter.")
        if m := re.match(r"How big was (\w+)'s workforce at the end of (\d{4})\?", question):
            return f"{m.group(1)} had 5,000 employees at the end of the fourth quarter of {m.group(2)}."
        return question  # nothing to add: fall back to the question itself

    return ScriptedModel(policy, name="hyde")


def hypothetical(model: Model, question: str) -> str:
    return model.complete(f"Question: {question}", system=HYDE_SYSTEM).text.strip()


# --- 4. decomposition -------------------------------------------------------

DECOMPOSE_SYSTEM = (
    "If the question asks about more than one company, period or fact, split it into standalone "
    "sub-questions, one per line. Each sub-question must make sense on its own. "
    "If it asks one thing, return it unchanged."
)


def scripted_decomposer() -> ScriptedModel:
    """Replays hand-written sub-questions for the comparison set.

    For any other question it splits at ", and", and leaves the second half as
    it is, pronouns included. That is the programmed flaw.
    """
    canned = {}
    for item in load_jsonl("comparisons.jsonl"):
        subs = "\n".join(item["scripted_subquestions"])
        canned[item["question"]] = canned[expand_quarters(item["question"])] = subs  # raw or already rewritten

    def policy(messages: Sequence[Message], system: str, tools: Sequence[ToolSpec]) -> str:
        question = _latest(messages, "Question:")
        if question in canned:
            return canned[question]
        if ", and " in question:
            first, second = question.split(", and ", 1)
            return f"{first.rstrip('?')}?\n{second[0].upper()}{second[1:]}"
        return question

    return ScriptedModel(policy, name="decomposer")


def decompose(model: Model, question: str) -> list[str]:
    reply = model.complete(f"Question: {question}", system=DECOMPOSE_SYSTEM).text
    return [line.strip() for line in reply.splitlines() if line.strip()]


# --- 5. filter extraction ---------------------------------------------------

FILTER_SYSTEM = (
    "Extract search filters from the question as JSON with the keys ticker (one of NORD, VNTR, SOLV, BREN, "
    "KALD, or null), year (a number or null) and quarter (Q1 to Q4, or null). In the list 'inferred', name "
    "every key whose value the question does not state outright. Reply with JSON only."
)

MONTHS = {"january": "Q1", "february": "Q1", "march": "Q1", "april": "Q2", "may": "Q2", "june": "Q2", "july": "Q3",
          "august": "Q3", "september": "Q3", "october": "Q4", "november": "Q4", "december": "Q4"}
# Vague periods the scripted model resolves by guessing. "summer" -> Q2 is
# wrong for a price rise on 1 July; that is the programmed flaw.
VAGUE = {"early 2025": "Q1", "start of the year": "Q1", "end of 2025": "Q4", "spring": "Q2", "summer": "Q2"}


def scripted_filter_extractor() -> ScriptedModel:
    def policy(messages: Sequence[Message], system: str, tools: Sequence[ToolSpec]) -> str:
        question = _latest(messages, "Question:")
        low = question.lower()
        out: dict[str, Any] = {"ticker": None, "year": None, "quarter": None, "inferred": []}
        for name, ticker in COMPANIES.items():
            if name in low:
                out["ticker"] = ticker
        if m := re.search(r"\b(20\d\d)\b", low):
            out["year"] = int(m.group(1))
        if m := re.search(r"\bq([1-4])\b", low):
            out["quarter"] = f"Q{m.group(1)}"
        elif m := re.search(r"\b(first|second|third|fourth) quarter", low):
            out["quarter"] = QUARTER_OF[m.group(1)]
        else:
            guess = next((q for phrase, q in VAGUE.items() if phrase in low), None) or next(
                (q for month, q in MONTHS.items() if re.search(rf"\b{month}\b", low)), None)
            if guess:
                out["quarter"] = guess
                out["inferred"].append("quarter")
        return json.dumps(out)

    return ScriptedModel(policy, name="filters")


def extract_filters(model: Model, question: str) -> dict[str, Any]:
    reply = model.complete(f"Question: {question}", system=FILTER_SYSTEM).text
    try:
        data = json.loads(reply)
    except json.JSONDecodeError:
        return {"inferred": []}
    return data if isinstance(data, dict) else {"inferred": []}


# --- 6. routing -------------------------------------------------------------

ROUTE_SYSTEM = (
    "Choose where to send the user's message. Reply with one word: 'reports' to search the interim reports "
    "for a fact, 'sql' when the answer must be computed over several companies or periods, or 'none' when "
    "no lookup is needed (small talk, a definition, a request about the previous answer)."
)


def scripted_router() -> ScriptedModel:
    """Keyword rules. "average" always goes to SQL, which is wrong for one of the test messages."""

    def policy(messages: Sequence[Message], system: str, tools: Sequence[ToolSpec]) -> str:
        low = _latest(messages, "Message:").lower()
        if re.search(r"\b(average|highest|lowest|rank|total|across all)\b", low):
            return "sql"
        if any(name in low for name in COMPANIES):
            return "reports"
        return "none"

    return ScriptedModel(policy, name="router")


def route(model: Model, message: str) -> str:
    return model.complete(f"Message: {message}", system=ROUTE_SYSTEM).text.strip().lower()


# --- the models, switchable to live -----------------------------------------


class Models:
    """One model per step, so that calls and tokens can be counted per step."""

    def __init__(self) -> None:
        self.rewriter = get_model(scripted_rewriter())
        self.expander = get_model(scripted_expander())
        self.hyde = get_model(scripted_hyde())
        self.decomposer = get_model(scripted_decomposer())
        self.filters = get_model(scripted_filter_extractor())
        self.router = get_model(scripted_router())
