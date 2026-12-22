"""Exercise 2: a misheard name that is itself a real medicine.

python -m ch11.solutions.ex2_sound_alike

The recogniser returns "hydralazine" where the doctor said "hydroxyzine". Both
are in the vocabulary, so the corrector has nothing to fix. The only defence in
code is to know which names are easily confused and to say so on the review
screen. The pair below is for illustration; a real list comes from your
clinical safety team.
"""

from __future__ import annotations

from ..confirm import build_review
from ..correct import correct
from ..extract import Medication, Record
from ..transcribe import transcribe
from ..transcript import load_vocabulary

CONFUSABLE = [{"hydroxyzine", "hydralazine"}]


def confusable_flag(name: str) -> str | None:
    for pair in CONFUSABLE:
        if name in pair:
            other = next(iter(pair - {name}))
            return f"{name!r} sounds like {other!r}: play the recording and confirm which was said"
    return None


def main() -> None:
    vocabulary = load_vocabulary() + ["hydralazine"]
    segments = transcribe("consult.wav")
    for s in segments:
        s.text = s.text.replace("hydroxy zeen", "hydralazine")  # what a different recogniser might hear
    corrected, log = correct(segments, vocabulary)
    line = next(s for s in corrected if "hydralazine" in s.text)
    print(f"after correction: [{line.timestamp}] {line.text}")
    print(f"corrections that touched it: {[c for c in log if c.timestamp == line.timestamp]}")

    # The extractor copies the name it is given; nothing downstream can know better.
    medication = Medication(name="hydralazine", dose="25 mg", frequency="one tablet at night", status="new",
                            evidence=[line.text])
    item = build_review(Record(allergies=[], medications=[medication]), corrected, log)[0]
    print(f"flags from the chapter's review step: {item.flags}")
    print(f"flag from the confusable list: {confusable_flag(medication.name)}")


if __name__ == "__main__":
    main()
