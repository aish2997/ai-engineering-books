"""Exercise 3: how much of a word error rate is formatting?

python -m ch11.solutions.ex3_normalisation

Many recognisers write "25 mg" where the reference says "twenty-five
milligrams". Scored naively, that is three errors on words that were heard
perfectly.
"""

from __future__ import annotations

import re

from ..transcribe import transcribe
from ..transcript import Segment, load
from ..wer import align, normalise

AS_DIGITS = {
    "five hundred milligrams": "500 mg",
    "twenty-five milligrams": "25 mg",
    "ten milligrams": "10 mg",
    "twenty milligrams": "20 mg",
    "four weeks": "4 weeks",
    "two weeks": "2 weeks",
    "Two tablets": "2 tablets",
}
SPOKEN = {"500": "five hundred", "25": "twenty five", "10": "ten", "20": "twenty", "4": "four", "2": "two",
          "mg": "milligrams"}


def digit_style(segments: list[Segment]) -> list[Segment]:
    out = []
    for s in segments:
        text = s.text
        for spoken, written in AS_DIGITS.items():
            text = text.replace(spoken, written)
        out.append(Segment(s.start, s.speaker, text))
    return out


def normalise_numbers(text: str) -> list[str]:
    words = []
    for word in normalise(text):
        words += SPOKEN.get(word, word).split()
    return words


def wer(reference: list[Segment], hypothesis: list[Segment], tokenise) -> str:
    a = align(tokenise(" ".join(s.text for s in reference)), tokenise(" ".join(s.text for s in hypothesis)))
    return f"{a.substitutions + a.deletions + a.insertions}/{a.reference_words} = {a.wer:.1%}"


def main() -> None:
    reference, hypothesis = load("reference.txt"), digit_style(transcribe("consult.wav"))
    print(f"recogniser output now reads: {hypothesis[8].text[-60:]!r}")
    print(f"WER, punctuation and case normalised only: {wer(reference, hypothesis, normalise)}")
    print(f"WER, numbers and units normalised as well:  {wer(reference, hypothesis, normalise_numbers)}")
    print("The second figure is the recogniser's real error rate. When you compare vendors,")
    print("run every transcript through the same normaliser before scoring.")


if __name__ == "__main__":
    main()
