"""Step 2: the version 1 schema with validation and the repair loop.

    python -m ch04.extract_v1
"""

from common import Model, get_model

from .prompts import prompt_v1
from .schema_v1 import Record
from .scripted_journa import scripted_journa
from .structured import ask_structured
from .transcripts import load_transcript, transcript_ids


def extract_v1(model: Model, transcript: str, log=lambda line: None) -> Record:
    return ask_structured(model, prompt_v1(transcript), Record, log=log)


if __name__ == "__main__":
    model = get_model(scripted_journa())
    records = {}
    for tid in transcript_ids():
        print(tid)
        records[tid] = extract_v1(model, load_transcript(tid), log=lambda line: print("  " + line.replace("\n", "\n    ")))
    print("\nMedications in the validated records:")
    for tid, record in records.items():
        for med in record.medications:
            print(f"  {tid}  {med.name:<20} dose={med.dose!r:<10} frequency={med.frequency!r}")
