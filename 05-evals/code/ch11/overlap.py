"""ROUGE-1 from scratch, and a case where it ranks two summaries the wrong way round.

Run from the code/ folder:  python -m ch11.overlap
"""

from __future__ import annotations

import re
from collections import Counter


def rouge_1(candidate: str, reference: str) -> dict[str, float]:
    """Overlap of single words (unigrams) between a candidate and a reference."""
    c = Counter(re.findall(r"\w+", candidate.lower()))
    r = Counter(re.findall(r"\w+", reference.lower()))
    overlap = sum((c & r).values())  # each word counts as often as it appears in both
    precision = overlap / sum(c.values())
    recall = overlap / sum(r.values())
    f1 = 2 * precision * recall / (precision + recall) if overlap else 0.0
    return {"precision": precision, "recall": recall, "f1": f1}


REFERENCE = (
    "Your blood pressure is still higher than we want. Increase amlodipine to 10 mg once a day, "
    "keep measuring your blood pressure at home and cut down on salt. Come back in four weeks."
)
SUMMARIES = {
    "wrong dose, same wording": (
        "Your blood pressure is still higher than we want. Keep taking amlodipine 5 mg every morning, "
        "keep measuring your blood pressure at home and cut down on salt. Come back in four weeks."
    ),
    "correct, reworded": (
        "Your readings are still too high, so the amlodipine dose goes up to 10 mg daily. Eat less "
        "salt, continue checking your pressure at home, and book a visit four weeks from now."
    ),
}


def main() -> None:
    for name, text in SUMMARIES.items():
        scores = rouge_1(text, REFERENCE)
        print(f"{name:<26} ROUGE-1 recall {scores['recall']:.2f}  precision {scores['precision']:.2f}  F1 {scores['f1']:.2f}")


if __name__ == "__main__":
    main()
