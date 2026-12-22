"""Execution accuracy: run the generated query and compare its rows with the expected rows."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from common import Model

from .runner import Controls, Result, ask


def _norm(rows: list) -> list[tuple]:
    return [tuple(round(v, 2) if isinstance(v, float) else v for v in row) for row in rows]


def rows_match(got: list, expected: list, ordered: bool = False) -> bool:
    """Same rows, ignoring column names, and ignoring row order unless the question asks for a ranking."""
    a, b = _norm(got), _norm(expected)
    return a == b if ordered else sorted(a, key=repr) == sorted(b, key=repr)


def is_correct(result: Result, question: dict[str, Any]) -> bool:
    if question["answer"] is None:  # the right outcome is no result at all
        return bool(result.error)
    return result.ok and rows_match(result.rows, question["answer"], question.get("ordered", False))


def outcome(result: Result, question: dict[str, Any]) -> str:
    if is_correct(result, question):
        return "correct"
    if result.error:
        return "error"
    if result.truncated:
        return "truncated"
    return "wrong"


def run_set(model: Model, system: str, db: Path | str, questions: list[dict], controls: Controls) -> list[tuple[dict, Result]]:
    return [(q, ask(model, system, db, q["question"], controls)) for q in questions]


def accuracy(pairs: list[tuple[dict, Result]]) -> int:
    return sum(is_correct(r, q) for q, r in pairs)
