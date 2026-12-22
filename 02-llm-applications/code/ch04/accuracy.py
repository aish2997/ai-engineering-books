"""Field-level accuracy of each pipeline against the hand-labelled records.

    python -m ch04.accuracy
"""

from __future__ import annotations

from collections import Counter

from common import get_model

from .evidence import verify
from .extract_v1 import extract_v1
from .extract_v2 import extract_v2
from .normalise import normalise_dose, normalise_frequency
from .scripted_journa import scripted_journa
from .transcripts import load_labels, load_transcript, transcript_ids

FIELDS = ["symptoms", "medication names", "dose", "frequency"]


def comparable(record) -> dict:
    """Reduce a v1 or v2 record to the labelled form: normalised doses and enum frequencies."""
    return {
        "symptoms": sorted(s.lower() for s in record.symptoms),
        "medications": {
            m.name.lower(): {"dose": normalise_dose(m.dose), "frequency": normalise_frequency(m.frequency)}
            for m in record.medications
        },
    }


def score(predicted: dict, expected: dict) -> tuple[Counter, Counter, list[str]]:
    """Count correct and total fields for one transcript, and describe each miss."""
    right, total, misses = Counter(), Counter(), []
    total["symptoms"] += 1
    right["symptoms"] += predicted["symptoms"] == sorted(expected["symptoms"])
    total["medication names"] += 1
    right["medication names"] += set(predicted["medications"]) == set(expected["medications"])
    for name, want in expected["medications"].items():
        got = predicted["medications"].get(name, {})
        for field in ("dose", "frequency"):
            total[field] += 1
            if got.get(field, "missing") == want[field]:
                right[field] += 1
            else:
                misses.append(f"{name}.{field}: got {got.get(field, 'missing')!r}, expected {want[field]!r}")
    return right, total, misses


def evaluate(name: str, extract) -> None:
    labels = load_labels()
    right, total, misses = Counter(), Counter(), []
    for tid in transcript_ids():
        r, t, m = score(comparable(extract(load_transcript(tid))), labels[tid])
        right, total = right + r, total + t
        misses += [f"{tid} {line}" for line in m]
    cells = "   ".join(f"{f} {right[f]}/{total[f]}" for f in FIELDS)
    all_right, all_total = sum(right.values()), sum(total.values())
    print(f"{name}\n  {cells}\n  all fields {all_right}/{all_total} = {all_right / all_total:.0%}")
    for line in misses:
        print(f"  miss: {line}")


if __name__ == "__main__":
    model = get_model(scripted_journa())
    evaluate("v1 schema, repair loop", lambda t: extract_v1(model, t))
    evaluate("v2 schema, repair loop", lambda t: extract_v2(model, t))
    evaluate("v2 schema, repair loop, evidence check", lambda t: verify(extract_v2(model, t), t)[0])
