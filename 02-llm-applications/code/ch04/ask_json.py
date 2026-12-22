"""Step 1: ask for JSON in the prompt and trust what comes back.

    python -m ch04.ask_json
"""

import json

from common import get_model

from .prompts import prompt_v1
from .scripted_journa import scripted_journa
from .transcripts import load_transcript, transcript_ids


def naive_extract(text: str) -> str:
    """Parse the reply and use it the way application code would."""
    record = json.loads(text)
    doses = [m["dose"].upper() for m in record["medications"]]
    return f"{len(record['symptoms'])} symptoms, doses {doses}, plan: {record['plan'][:30]}..."


if __name__ == "__main__":
    model = get_model(scripted_journa())
    for tid in transcript_ids():
        reply = model.complete(prompt_v1(load_transcript(tid)))
        try:
            print(f"{tid}: ok     {naive_extract(reply.text)}")
        except Exception as error:  # shown on purpose: each failure is a different exception
            print(f"{tid}: FAILED {type(error).__name__}: {error}")
