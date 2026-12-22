"""Step 1 of building the graph: read each filing and extract relationships into the fixed schema."""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Sequence

from pydantic import ValidationError

from common import Message, Model, ScriptedModel, ToolSpec, get_model
from ragkit import Doc

from .schema import RELATIONS, Triple, check

FILINGS = Path(__file__).parent / "data" / "filings"
TRUTH = Path(__file__).parent / "data" / "truth.json"

SYSTEM = (
    "You extract relationships from company filings. Return a JSON list and nothing else. Each item has: subject, "
    "subject_type, predicate, object, object_type, evidence, and role where the relationship has one. Use only "
    "these relationship types:\n"
    + "\n".join(f"- {name}: ({start})-[{name}]->({end}); {meaning}" for name, (start, end, meaning) in RELATIONS.items())
    + "\nCopy names exactly as written. `evidence` must be one sentence copied word for word from the filing. "
    "Extract only what the filing states as fact. If nothing fits the schema, return []."
)


def load_filings(folder: Path = FILINGS) -> list[Doc]:
    docs = []
    for path in sorted(folder.glob("*.md")):
        text = path.read_text()
        docs.append(Doc(path.stem, text.splitlines()[0].lstrip("# ").strip(), text, {"date": re.search(r"Date: (\S+)", text).group(1)}))
    return docs


# --- the scripted model -------------------------------------------------------

_P, _C = "Person", "Company"
_PATTERNS: list[tuple[str, str, str, str]] = [  # (regex with groups s and o, predicate, subject type, object type)
    (r"^(?P<o>.+?) has appointed (?P<s>.+?) as (?P<role>.+?)\.$", "EXECUTIVE_OF", _P, _C),
    (r"^(?P<s>.+?) is the (?P<role>chief .+?) of (?P<o>.+?)\.$", "EXECUTIVE_OF", _P, _C),
    (r"^(?P<s>.+?) was elected to the board of directors of (?P<o>.+?)\.$", "BOARD_MEMBER_OF", _P, _C),
    (r"^(?P<s>.+?) has joined the board of (?P<o>.+?)\.$", "BOARD_MEMBER_OF", _P, _C),
    (r"^The annual general meeting of (?P<o>.+?) elected (?P<s>.+?) as a member of the board\.$", "BOARD_MEMBER_OF", _P, _C),
    (r"^(?P<s>.+?) is a wholly owned subsidiary of (?P<o>.+?)\.$", "SUBSIDIARY_OF", _C, _C),
    (r"^(?P<o>.+?) owns all shares in its subsidiary (?P<s>.+?)\.$", "SUBSIDIARY_OF", _C, _C),
    (r"^(?P<s>.+?) has signed an agreement to supply .+? to (?P<o>.+?)\.$", "SUPPLIES", _C, _C),
    (r"^(?P<o>.+?) has selected (?P<s>.+?) as its supplier of .+?\.$", "SUPPLIES", _C, _C),
    (r"^(?P<o>.+?) became a customer of (?P<s>.+?) for .+?\.$", "SUPPLIES", _C, _C),
    # Two things a real model does and the pipeline has to catch:
    # a relationship type that is not in the schema...
    (r"^(?P<s>.+?) and (?P<o>.+?) have entered into a strategic partnership", "PARTNER_OF", _C, _C),
    # ...and a proposal reported as a fact, with the "evidence" reworded to fit.
    (r"^The nomination committee of (?P<o>.+?) proposes (?P<s>.+?) for election to the board\.$", "BOARD_MEMBER_OF", _P, _C),
]


def _policy(messages: Sequence[Message], system: str, tools: Sequence[ToolSpec]) -> str:
    filing = str(messages[-1]["content"])
    found = []
    for line in filing.splitlines():
        for pattern, predicate, s_type, o_type in _PATTERNS:
            m = re.match(pattern, line.strip())
            if not m:
                continue
            evidence = line.strip()
            if "proposes" in line:
                evidence = f"{m['s']} was elected to the board of {m['o']}."
            item = {"subject": m["s"], "subject_type": s_type, "predicate": predicate, "object": m["o"], "object_type": o_type,
                    "evidence": evidence}
            if "role" in m.groupdict():
                item["role"] = m["role"]
            found.append(item)
            break
    return json.dumps(found, ensure_ascii=False)


def extraction_model() -> ScriptedModel:
    return ScriptedModel(_policy, name="extractor")


# --- the pipeline step --------------------------------------------------------


def extract(model: Model, filing: Doc) -> tuple[list[Triple], list[tuple[str, str]]]:
    """Ask the model for triples; keep the ones that pass `check`. Returns (accepted, [(reason, raw item)])."""
    reply = model.complete(filing.text, system=SYSTEM)
    accepted, rejected = [], []
    try:
        items = json.loads(reply.text)
    except json.JSONDecodeError:
        return [], [("reply is not JSON", reply.text[:80])]
    for item in items:
        try:
            triple = Triple(**item, source=filing.id)
        except (ValidationError, TypeError):
            rejected.append(("item does not fit the Triple model", json.dumps(item, ensure_ascii=False)))
            continue
        reason = check(triple, filing.text)
        if reason:
            rejected.append((reason, f"{triple.subject} -{triple.predicate}-> {triple.object}"))
        else:
            accepted.append(triple)
    return accepted, rejected


def extract_all(model: Model | None = None, filings: Sequence[Doc] | None = None) -> tuple[list[Triple], list[tuple[str, str, str]]]:
    model = model or get_model(extraction_model())
    triples, rejected = [], []
    for filing in filings if filings is not None else load_filings():
        ok, bad = extract(model, filing)
        triples += ok
        rejected += [(filing.id, reason, what) for reason, what in bad]
    return triples, rejected


def main() -> None:
    filings = load_filings()
    model = get_model(extraction_model())
    example = next(f for f in filings if "customer of" in f.text)
    print(example.text)
    print(model.complete(example.text, system=SYSTEM).text, "\n")

    triples, rejected = extract_all(model, filings)
    print(f"{len(filings)} filings -> {len(triples)} triples accepted, {len(rejected)} rejected")
    for filing_id, reason, what in rejected:
        print(f"  rejected {filing_id}: {what}  ({reason})")
    print("by type:", dict(Counter(t.predicate for t in triples)))
    names = {(t.subject_type, t.subject) for t in triples} | {(t.object_type, t.object) for t in triples}
    print(f"distinct names: {sum(1 for kind, _ in names if kind == 'Company')} for companies, "
          f"{sum(1 for kind, _ in names if kind == 'Person')} for people")


if __name__ == "__main__":
    main()
