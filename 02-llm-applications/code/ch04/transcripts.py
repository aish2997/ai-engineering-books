"""Load Journa's (fictional) consultation transcripts and their labels."""

from __future__ import annotations

import json
import re
from datetime import date
from pathlib import Path

DATA = Path(__file__).parent / "data"


def transcript_ids() -> list[str]:
    return sorted(p.stem for p in (DATA / "transcripts").glob("*.txt"))


def load_transcript(transcript_id: str) -> str:
    return (DATA / "transcripts" / f"{transcript_id}.txt").read_text().strip()


def visit_date(transcript: str) -> date:
    return date.fromisoformat(re.search(r"^Date: (\S+)", transcript, flags=re.M).group(1))


def load_labels() -> dict[str, dict]:
    return json.loads((DATA / "labels.json").read_text())
