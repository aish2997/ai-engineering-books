"""Check in code that each evidence quote really is in the transcript."""

from __future__ import annotations

import re

from .schema_v2 import Record


def _squash(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def quote_in(transcript: str, quote: str | None) -> bool:
    return bool(quote) and _squash(quote) in _squash(transcript)


def _number(text: str) -> str | None:
    found = re.search(r"\d+(?:\.\d+)?", text)
    return found.group(0) if found else None


def verify(record: Record, transcript: str) -> tuple[Record, list[str]]:
    """Return a copy with unsupported values removed, and the list of what to review."""
    checked = record.model_copy(deep=True)
    review: list[str] = []
    for med in checked.medications:
        if med.dose is not None:
            if not quote_in(transcript, med.dose_evidence):
                review.append(f"{med.name}.dose '{med.dose}': quote not in transcript: \"{med.dose_evidence}\"")
                med.dose, med.dose_evidence = None, None
            elif _number(med.dose) and _number(med.dose) not in (med.dose_evidence or ""):
                review.append(f"{med.name}.dose '{med.dose}': number does not appear in its quote")
                med.dose, med.dose_evidence = None, None
        if med.frequency != "not_stated" and not quote_in(transcript, med.frequency_evidence):
            review.append(f"{med.name}.frequency '{med.frequency}': quote not in transcript")
            med.frequency, med.frequency_evidence = "not_stated", None
    return checked, review
