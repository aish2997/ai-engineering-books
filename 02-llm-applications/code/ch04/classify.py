"""Classification is a structured output with one enum field.

    python -m ch04.classify
"""

import json
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from common import get_model

from .scripted_journa import scripted_journa
from .structured import ask_structured
from .transcripts import load_transcript, transcript_ids


class Visit(BaseModel):
    model_config = ConfigDict(extra="forbid")

    visit_type: Literal["new_problem", "follow_up", "medication_review"] = Field(
        description="new_problem: the patient presents a complaint not seen before. "
        "follow_up: a review of a condition already being treated. "
        "medication_review: the visit is only about adjusting or renewing medication."
    )


PROMPT = """Classify the consultation inside the <transcript> tags.

<transcript>
{transcript}
</transcript>

Reply with one JSON object that matches this JSON Schema, and nothing else:
{schema}"""

if __name__ == "__main__":
    model = get_model(scripted_journa())
    schema = json.dumps(Visit.model_json_schema())
    for tid in transcript_ids():
        notes: list[str] = []
        visit = ask_structured(model, PROMPT.format(transcript=load_transcript(tid), schema=schema), Visit, log=notes.append)
        print(f"{tid}: {visit.visit_type:<12} ({len(notes)} call{'s' if len(notes) > 1 else ''})")
        if len(notes) > 1:
            print("   first reply rejected:", notes[0].splitlines()[1])
