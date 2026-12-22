"""The extraction prompts. Version 1 describes the JSON in words; version 2 embeds the schema."""

import json

from . import schema_v2

PROMPT_V1 = """Extract a medical record from the consultation transcript below.

Reply with a JSON object with these keys:
- "symptoms": a list of strings
- "medications": a list of objects, each with "name", "dose" and "frequency"
- "plan": a string

<transcript>
{transcript}
</transcript>"""

PROMPT_V2 = """Extract a medical record from the consultation transcript inside the <transcript> tags.

<transcript>
{transcript}
</transcript>

Reply with one JSON object that matches this JSON Schema, and nothing else:
{schema}

Rules:
- Record only what is said in the transcript. If a dose is not said, set "dose" to null. Do not fill in a usual dose: a clinician signs this record, and a plausible invented dose is more dangerous than an empty field.
- Each evidence field is an exact quote copied from the transcript, long enough to show both the drug and the value. It is checked against the transcript by code."""


def prompt_v1(transcript: str) -> str:
    return PROMPT_V1.format(transcript=transcript)


def prompt_v2(transcript: str) -> str:
    schema = json.dumps(schema_v2.Record.model_json_schema(), indent=2)
    return PROMPT_V2.format(transcript=transcript, schema=schema)
