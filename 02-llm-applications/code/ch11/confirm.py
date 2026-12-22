"""Stage 5: a person confirms the risky fields before the record is final.

python -m ch11.confirm
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field

from .correct import Correction, correct
from .extract import Medication, Record, extract, print_record
from .transcribe import transcribe
from .transcript import DATA, Segment, load_vocabulary


@dataclass
class ReviewItem:
    medication: Medication
    sources: list[Segment]  # where in the recording the evidence was found
    flags: list[str] = field(default_factory=list)


class Unconfirmed(Exception):
    pass


def locate(quote: str, segments: list[Segment]) -> Segment | None:
    """Find the segment a quote came from. Code does this; the model is not asked for timestamps."""
    return next((s for s in segments if quote and quote in s.text), None)


def build_review(record: Record, segments: list[Segment], corrections: list[Correction]) -> list[ReviewItem]:
    corrected_at = {c.timestamp: c for c in corrections}
    items = []
    for medication in record.medications:
        item = ReviewItem(medication, [])
        for quote in medication.evidence:
            segment = locate(quote, segments)
            if segment is None:
                item.flags.append(f"evidence not found in transcript: {quote[:40]!r}")
                continue
            item.sources.append(segment)
            if segment.timestamp in corrected_at:
                c = corrected_at[segment.timestamp]
                item.flags.append(f"transcript corrected here: heard {c.heard!r}, replaced with {c.replaced_with!r}")
        if not any(medication.name.lower() in s.text.lower() for s in item.sources):
            item.flags.append(f"the name {medication.name!r} does not appear in the evidence")
        items.append(item)
    return items


def print_review(items: list[ReviewItem]) -> None:
    for item in items:
        m = item.medication
        print(f"{m.status.upper():<8} {m.name}, {m.dose}, {m.frequency}")
        for s in item.sources:
            print(f"    [{s.timestamp}] {s.speaker}: {s.text}")
        for flag in item.flags:
            print(f"    CHECK: {flag}")


def finalise(record: Record, decisions: dict[str, dict]) -> Record:
    """Apply the clinician's decisions. Every medicine needs one; there is no default."""
    final = []
    for medication in record.medications:
        decision = decisions.get(medication.name)
        if decision is None:
            raise Unconfirmed(f"{medication.name} has not been reviewed")
        if decision["action"] == "reject":
            continue
        final.append(medication.model_copy(update=decision.get("changes", {})))
    return Record(allergies=record.allergies, medications=final)


def load_decisions() -> dict[str, dict]:
    return json.loads((DATA / "clinician_review.json").read_text())


def main() -> None:
    raw = transcribe("consult.wav")
    print("flags when the raw transcript goes straight to extraction:")
    for item in build_review(extract(raw), raw, []):
        for flag in item.flags:
            print(f"  {item.medication.name}: {flag}")
    print()
    print("review screen after vocabulary correction:")
    segments, corrections = correct(raw, load_vocabulary())
    record = extract(segments)
    print_review(build_review(record, segments, corrections))

    print()
    try:
        finalise(record, {"metformin": {"action": "confirm"}})
    except Unconfirmed as error:
        print(f"finalise with one decision: refused ({error})")
    final = finalise(record, load_decisions())
    print("finalise with the clinician's five decisions:")
    print_record(final)


if __name__ == "__main__":
    main()
