"""Load the contract and split it into numbered clauses."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

DATA = Path(__file__).parent / "data"
TITLE = "Master Services Agreement between Corvane Systems Inc. and Brightwater Logistics Ltd, 1 March 2025"

HEADING = re.compile(r"^(\d+)\. (.+)$", re.MULTILINE)


@dataclass(frozen=True)
class Clause:
    number: int
    title: str
    text: str  # the sub-clauses, without the heading line


def load_text() -> str:
    return (DATA / "contract.md").read_text(encoding="utf-8")


def split_clauses(text: str) -> list[Clause]:
    """Cut the contract at each top-level heading such as '13. Termination'."""
    headings = list(HEADING.finditer(text))
    clauses = []
    for here, following in zip(headings, headings[1:] + [None]):
        end = following.start() if following else len(text)
        clauses.append(Clause(int(here.group(1)), here.group(2), text[here.end() : end].strip()))
    return clauses


def load_clauses() -> list[Clause]:
    return split_clauses(load_text())


def load_questions() -> list[dict]:
    return json.loads((DATA / "questions.json").read_text(encoding="utf-8"))
