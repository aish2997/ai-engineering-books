"""The scorer Helpline already had before the error analysis."""

from __future__ import annotations

from typing import Any

from evalkit import Case, Score


def correct(case: Case, trace: dict[str, Any]) -> Score:
    """Pass if the answer contains every required fact and no forbidden claim.

    In the real Helpline this verdict comes from an LLM judge. A contains
    check stands in for it here so that the run is offline and deterministic.
    """
    answer = trace["output"].lower()
    missing = [s for s in case.expected["must_include"] if s.lower() not in answer]
    forbidden = [s for s in case.expected.get("must_not", []) if s.lower() in answer]
    ok = not missing and not forbidden
    reason = "; ".join(
        part
        for part in (f"missing {missing}" if missing else "", f"forbidden {forbidden}" if forbidden else "")
        if part
    )
    return Score("correct", 1.0 if ok else 0.0, reason)
