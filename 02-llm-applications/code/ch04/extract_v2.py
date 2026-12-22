"""Step 3: the version 2 schema, then evidence checks and normalising in code.

    python -m ch04.extract_v2
"""

from common import Model, get_model

from .evidence import verify
from .normalise import normalise_dose, resolve_follow_up
from .prompts import prompt_v2
from .schema_v2 import Record
from .scripted_journa import scripted_journa
from .structured import ask_structured
from .transcripts import load_transcript, transcript_ids, visit_date


def extract_v2(model: Model, transcript: str, log=lambda line: None) -> Record:
    return ask_structured(model, prompt_v2(transcript), Record, log=log)


if __name__ == "__main__":
    model = get_model(scripted_journa())
    for tid in transcript_ids():
        transcript = load_transcript(tid)
        print(tid)
        raw = extract_v2(model, transcript, log=lambda line: print("  " + line.replace("\n", "\n    ")))
        record, review = verify(raw, transcript)
        for med in record.medications:
            print(f"  {med.name:<20} dose={normalise_dose(med.dose)!r:<10} frequency={med.frequency}")
        print(f"  follow-up: {record.follow_up!r} -> {resolve_follow_up(record.follow_up, visit_date(transcript))}")
        for item in review:
            print(f"  REVIEW {item}")
