"""Exercise 2: extend normalisation so equivalent medication strings match.

Run from the code/ folder:  python -m ch11.solutions.ex2_units
"""

import re

from ch11.extraction import normalise

SYNONYMS = [
    (r"\bmcg\b|\bµg\b", "micrograms"),
    (r"\b(once|twice) a day\b", r"\1 daily"),
    (r"\bthree times a day\b", "three times daily"),
    (r"\bbd\b", "twice daily"),
    (r"\bod\b", "once daily"),
]


def normalise_medication(value: str) -> str:
    text = normalise(value)
    text = re.sub(r"(\d)(mcg|µg|micrograms)\b", r"\1 \2", text)
    for pattern, replacement in SYNONYMS:
        text = re.sub(pattern, replacement, text)
    return text


PAIRS = [
    ("Beclometasone 100mcg two puffs twice a day", "beclometasone 100 micrograms two puffs twice daily"),
    ("Ramipril 5mg OD", "ramipril 5 mg once daily"),
    ("amlodipine 5 mg once daily", "amlodipine 10 mg once daily"),  # must still differ
]


def main() -> None:
    for predicted, gold in PAIRS:
        before = normalise(predicted) == normalise(gold)
        after = normalise_medication(predicted) == normalise_medication(gold)
        print(f"{predicted!r} vs {gold!r}: before {before}, after {after}")


if __name__ == "__main__":
    main()
