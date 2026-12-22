"""Journa, the system under test: three tasks on one doctor-patient transcript.

Each task is one model call. Offline, the three models are scripted from
data/system_outputs.json, which contains deliberate mistakes for the evals
in this chapter to find.
"""

from __future__ import annotations

import json
from pathlib import Path

from common import ScriptedModel, get_model

DATA = Path(__file__).parent / "data"
VISIT_TYPES = ["new complaint", "follow-up", "medication review"]
RECORD_FIELDS = ["chief_complaint", "symptoms", "medications", "allergies", "follow_up_days"]


def load_visits() -> list[dict]:
    lines = (DATA / "visits.jsonl").read_text().splitlines()
    return [json.loads(line) for line in lines if line.strip()]


_outputs = json.loads((DATA / "system_outputs.json").read_text())


def _scripted(field: str) -> ScriptedModel:
    rules = []
    for visit_id, out in _outputs.items():
        value = out[field]
        rules.append((f"[visit {visit_id}]", value if isinstance(value, str) else json.dumps(value)))
    return ScriptedModel(rules, name=f"journa-{field}")


_classifier = get_model(_scripted("visit_type"))
_extractor = get_model(_scripted("record"))
_summariser = get_model(_scripted("summary"))


def _prompt(visit: dict) -> str:
    return f"[visit {visit['id']}]\n{visit['transcript']}"


def classify_visit(visit: dict) -> str:
    system = f"Classify the visit as one of: {', '.join(VISIT_TYPES)}. Reply with the label only."
    return _classifier.complete(_prompt(visit), system=system).text.strip().lower()


def extract_record(visit: dict) -> dict:
    system = (
        "Extract a JSON object with the fields chief_complaint (string), symptoms (list), "
        "medications (list of 'name dose frequency' strings), allergies (list) and "
        "follow_up_days (integer or null). Use only what the transcript says."
    )
    return json.loads(_extractor.complete(_prompt(visit), system=system).text)


def write_summary(visit: dict) -> str:
    system = (
        "Write a summary of this visit for the patient, in plain language, in at most "
        "60 words. Include every instruction the doctor gave. Do not add anything."
    )
    return _summariser.complete(_prompt(visit), system=system).text
