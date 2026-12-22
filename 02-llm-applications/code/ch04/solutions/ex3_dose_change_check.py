"""Exercise 3: a rule for the error the quote check missed (a dose change, old value read).

    python -m ch04.solutions.ex3_dose_change_check
"""

import re

from common import get_model

from ..evidence import verify
from ..extract_v2 import extract_v2
from ..scripted_journa import scripted_journa
from ..transcripts import load_transcript, transcript_ids


def ambiguous_dose_quotes(record) -> list[str]:
    """Flag a dose whose evidence quote contains more than one number: the model had to choose."""
    flags = []
    for med in record.medications:
        numbers = re.findall(r"\d+(?:\.\d+)?", med.dose_evidence or "")
        if med.dose is not None and len(set(numbers)) > 1:
            flags.append(f"{med.name}.dose '{med.dose}': quote has several numbers {numbers}: \"{med.dose_evidence}\"")
    return flags


if __name__ == "__main__":
    model = get_model(scripted_journa())
    flagged = fields = 0
    for tid in transcript_ids():
        transcript = load_transcript(tid)
        record, review = verify(extract_v2(model, transcript), transcript)
        extra = ambiguous_dose_quotes(record)
        fields += len(record.medications)
        flagged += len(review) + len(extra)
        for line in review + extra:
            print(f"{tid} REVIEW {line}")
    print(f"{flagged} of {fields} dose fields sent to a person")
    # The rule catches the amlodipine error. It would also flag a correct value quoted as
    # "250 milligrams per 5 millilitres", so it trades reviewer time for safety.
