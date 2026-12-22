"""The record Journa extracts. Plain Pydantic: no framework imports here."""
from __future__ import annotations

import json

from pydantic import BaseModel, Field, ValidationError

NOT_STATED = "not stated"


class Medication(BaseModel):
    name: str = Field(description="Drug name as said in the consultation")
    dose: str = Field(description=f'Strength per dose, e.g. "10 mg"; "{NOT_STATED}" if nobody said it')
    frequency: str = Field(description=f'How often it is taken; "{NOT_STATED}" if nobody said it')
    status: str = Field(description='"continue", "start" or "stop"')


class Record(BaseModel):
    symptoms: list[str]
    medications: list[Medication]
    plan: list[str]


def schema_text() -> str:
    """The JSON Schema as text, for putting into a prompt."""
    return json.dumps(Record.model_json_schema(), indent=2)


def describe_errors(error: ValidationError) -> str:
    """A short, stable description of what failed, to send back to the model."""
    return "; ".join(f"{'.'.join(str(p) for p in e['loc'])}: {e['msg']}" for e in error.errors())
