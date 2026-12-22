"""A transcript is a list of segments: who spoke, when, and what they said."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

DATA = Path(__file__).parent / "data"
_LINE = re.compile(r"\[(\d\d):(\d\d)\] (\w+): (.*)")


@dataclass
class Segment:
    start: int  # seconds from the start of the recording
    speaker: str
    text: str

    @property
    def timestamp(self) -> str:
        return f"{self.start // 60:02d}:{self.start % 60:02d}"

    def line(self) -> str:
        return f"[{self.timestamp}] {self.speaker}: {self.text}"


def parse(text: str) -> list[Segment]:
    segments = []
    for line in text.splitlines():
        match = _LINE.fullmatch(line.strip())
        if match:
            minutes, seconds, speaker, words = match.groups()
            segments.append(Segment(int(minutes) * 60 + int(seconds), speaker, words))
    return segments


def load(name: str) -> list[Segment]:
    return parse((DATA / name).read_text())


def render(segments: list[Segment]) -> str:
    return "\n".join(s.line() for s in segments)


def load_vocabulary() -> list[str]:
    lines = (DATA / "vocabulary.txt").read_text().splitlines()
    return [line.strip() for line in lines if line.strip() and not line.startswith("#")]
