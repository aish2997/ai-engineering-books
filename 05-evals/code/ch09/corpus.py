"""Load the sample corpus and the labelled questions."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from evalkit import Case, load_cases

DATA = Path(__file__).parent / "data"


@dataclass(frozen=True)
class Chunk:
    id: str
    doc: str
    heading: str
    kind: str  # "prose" or "table"
    text: str


def load_chunks() -> list[Chunk]:
    lines = (DATA / "chunks.jsonl").read_text().splitlines()
    return [Chunk(**json.loads(line)) for line in lines if line.strip()]


def load_questions() -> list[Case]:
    return load_cases(DATA / "questions.jsonl")


def answer_chunks(case: Case) -> set[str]:
    """Chunks that contain the answer (grade 2). Grade 1 means 'related'."""
    return {c for c, grade in case.expected["relevant"].items() if grade == 2}
