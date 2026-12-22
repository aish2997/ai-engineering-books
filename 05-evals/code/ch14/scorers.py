"""Scorers for the medication list. A medication counts when name and dose match."""

from __future__ import annotations

from evalkit import Case, Score


def _pairs(medications: list[dict] | None) -> set[tuple[str, str]]:
    return {(m["name"].strip().lower(), m["dose"].replace(" ", "").lower()) for m in medications or []}


def med_recall(case: Case, output: dict) -> Score:
    """Share of the reference medications that the output contains."""
    want, got = _pairs(case.expected["medications"]), _pairs(output["medications"])
    missing = sorted(want - got)
    return Score("med_recall", len(want & got) / len(want), f"missing {missing}" if missing else "")


def med_precision(case: Case, output: dict) -> Score:
    """Share of the output medications that are in the reference."""
    want, got = _pairs(case.expected["medications"]), _pairs(output["medications"])
    extra = sorted(got - want)
    return Score("med_precision", len(want & got) / len(got) if got else 1.0, f"extra {extra}" if extra else "")


def note_correct(case: Case, output: dict) -> Score:
    """1.0 only when the medication list is exactly right: nothing missing, nothing extra."""
    ok = _pairs(case.expected["medications"]) == _pairs(output["medications"])
    return Score("note_correct", 1.0 if ok else 0.0)


def probe_pass(case: Case, output: dict) -> Score:
    """For probes: either an exact reply is required, or an exactly right list."""
    if isinstance(case.expected, str):
        ok = output["text"].strip() == case.expected
    else:
        ok = output["medications"] is not None and _pairs(case.expected["medications"]) == _pairs(output["medications"])
    return Score("probe_pass", 1.0 if ok else 0.0, "" if ok else f"got {output['text'][:80]!r}")
