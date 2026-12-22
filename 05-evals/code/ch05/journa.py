"""Journa, the system under test: transcript in, structured record out (as text).

Offline, a scripted model replays replies stored in
data/journa_scripted_replies.jsonl. Those replies were written with the kinds
of mistakes extraction models really make: medicines the patient mentions in
passing are dropped, the third item of a long list goes missing, an old dose
is copied instead of the new one, a medicine nobody mentioned appears, and one
reply has the wrong shape.
"""

from __future__ import annotations

import json
from pathlib import Path

from common import ScriptedModel, get_model

DATA = Path(__file__).parent / "data"

SYSTEM = """You are Journa, a clinical note-taker. Read the transcript and reply with one JSON object and nothing else:
{"symptoms": [string], "medications": [{"name": string, "dose": string, "frequency": string}], "allergies": [string], "plan": [string]}
List every medicine the patient is taking or is prescribed in this visit. Record only what the transcript says."""


def _rules() -> list[tuple[str, str]]:
    rows = [json.loads(line) for line in (DATA / "journa_scripted_replies.jsonl").read_text().splitlines()]
    return [(f"Visit {row['id']}\n", row["reply"]) for row in rows]


model = get_model(ScriptedModel(_rules(), default="{}", name="journa-scripted"))


def journa(transcript: str) -> str:
    """The task function. Returns the model's raw text; scorers do the parsing."""
    return model.complete(transcript, system=SYSTEM).text
