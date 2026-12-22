"""Group free-form notes into named failure modes (axial coding).

    python -m ch08.group_notes

A model proposes a failure mode for each note. A person checks the proposals
and records corrections in data/manual_mapping.json. The corrections win.
Writes data/coded.jsonl: one row per failing trace with its final mode.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from common import ScriptedModel, get_model

DATA = Path(__file__).parent / "data"

# Which planted flaw shows up as which failure mode. Used only by make_data
# to write the reviewer's corrections, never by the grouping itself.
MODE_FOR_PLANTED = {
    "truncated_lookup": "invented_order_details",
    "retrieval_miss": "wrong_policy_cited",
    "stale_doc": "outdated_policy",
    "no_lookup": "no_order_lookup",
    "overpromise": "unauthorised_promise",
    "second_question": "ignored_second_question",
}


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def grouping_prompt(note: str, taxonomy: list[dict]) -> str:
    modes = "\n".join(f"- {m['id']}: {m['definition']}" for m in taxonomy)
    return (
        "A reviewer wrote a note about a failed support answer.\n"
        "Assign the note to exactly one failure mode from the list, or 'other'.\n"
        "Reply with the failure mode id only.\n\n"
        f"Failure modes:\n{modes}\n\nNote:\n{note}"
    )


# The scripted model reads only the note, with keyword rules checked in order.
# The rules are imperfect on purpose, the way a real model's grouping is.
_RULES: list[tuple[tuple[str, ...], str]] = [
    (("refund issued", "issued a full refund", "promise", "approved"), "unauthorised_promise"),
    (("14 days", "2023", "old policy", "outdated"), "outdated_policy"),
    (("policy", "retriev", "something else"), "wrong_policy_cited"),
    (("no lookup", "no tool call", "generic", "look up", "boilerplate", "route step"), "no_order_lookup"),
    (("two questions", "second part", "ignored"), "ignored_second_question"),
    (("made up", "invent", "guess", "hallucinat", "fake", "wrong", "doesn't match", "doesn't exist", "cut off", "placed_at"),
     "invented_order_details"),
]


def _scripted_grouper(prompt: str, system: str) -> str:
    note = prompt.split("Note:\n", 1)[-1].lower()
    return next((mode for needles, mode in _RULES if any(n in note for n in needles)), "other")


model = get_model(ScriptedModel(_scripted_grouper, name="scripted-grouper"))
_TAXONOMY = json.loads((DATA / "taxonomy.json").read_text())


def assign_with_model(note: str) -> str:
    reply = model.complete(grouping_prompt(note, _TAXONOMY)).text.strip()
    valid = {m["id"] for m in _TAXONOMY}
    return reply if reply in valid else "other"


def main() -> None:
    traces = {t["id"]: t for t in load_jsonl(DATA / "traces.jsonl")}
    notes = [n for n in load_jsonl(DATA / "notes.jsonl") if traces[n["trace_id"]]["scores"]["correct"] == 0]
    manual: dict[str, str] = json.loads((DATA / "manual_mapping.json").read_text())

    coded = []
    for n in notes:
        proposed = assign_with_model(n["note"])
        final = manual.get(n["trace_id"], proposed)
        coded.append({**n, "model": proposed, "mode": final})
    (DATA / "coded.jsonl").write_text("".join(json.dumps(c) + "\n" for c in coded))

    changed = [c for c in coded if c["model"] != c["mode"]]
    print(f"{len(coded)} notes on failing traces")
    print(f"model and reviewer agree on {len(coded) - len(changed)}, reviewer corrected {len(changed)}\n")
    print("Corrections (model -> reviewer):")
    for c in changed:
        print(f"  {c['trace_id']}  {c['model']:<24} -> {c['mode']:<24} | {c['note'][:58]}")
    print("\nModel's grouping          Final grouping")
    before, after = Counter(c["model"] for c in coded), Counter(c["mode"] for c in coded)
    for mode in sorted(set(before) | set(after), key=lambda m: -after[m]):
        print(f"  {mode:<26}{before[mode]:>3}   ->{after[mode]:>4}")


if __name__ == "__main__":
    main()
