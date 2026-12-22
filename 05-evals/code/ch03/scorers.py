"""The two scorers used in chapter 3."""

from __future__ import annotations

from evalkit import Case, Score


def exact_match(case: Case, output: str) -> Score:
    """Pass only if the output is character-for-character the expected text."""
    ok = output == case.expected
    return Score("exact_match", 1.0 if ok else 0.0)


def contains_key_facts(case: Case, output: str) -> Score:
    """Pass if every key fact for the case appears somewhere in the output."""
    facts: list[str] = case.metadata["key_facts"]
    missing = [f for f in facts if f.lower() not in output.lower()]
    if missing:
        return Score("contains_key_facts", 0.0, f"missing {missing}")
    return Score("contains_key_facts", 1.0)
