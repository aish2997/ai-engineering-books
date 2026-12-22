"""Stage 3: repair misheard domain terms using a vocabulary list.  python -m ch11.correct"""

from __future__ import annotations

import re
from dataclasses import dataclass
from difflib import SequenceMatcher

from .transcribe import transcribe
from .transcript import Segment, load, load_vocabulary
from .wer import report

THRESHOLD = 0.8
MIN_LETTERS = 6  # short words match too many things by accident


@dataclass
class Correction:
    timestamp: str
    heard: str
    replaced_with: str
    similarity: float


def _letters(words: list[str]) -> str:
    return re.sub(r"[^a-z]", "", "".join(words).lower())


def _match_at(tokens: list[str], i: int, vocabulary: list[str], threshold: float) -> tuple[int, str, float] | None:
    """Is a run of 1, 2 or 3 words starting at `i` nearly a vocabulary term? Best run wins."""
    best: tuple[int, str, float] | None = None
    for n in (1, 2, 3):  # a recogniser often splits an unknown word into several
        window = tokens[i : i + n]
        if len(window) < n or any(_letters([w]) in vocabulary for w in window):
            break  # ran off the end, or reached a term that is already right
        joined = _letters(window)
        if len(joined) < MIN_LETTERS:
            continue
        term, similarity = max(
            ((t, SequenceMatcher(None, joined, t).ratio()) for t in vocabulary), key=lambda pair: pair[1]
        )
        if similarity >= threshold and (best is None or similarity > best[2]):
            best = (n, term, similarity)
    return best


def correct_segment(segment: Segment, vocabulary: list[str], threshold: float) -> tuple[Segment, list[Correction]]:
    tokens, out, corrections, i = segment.text.split(), [], [], 0
    while i < len(tokens):
        match = _match_at(tokens, i, vocabulary, threshold)
        later = _match_at(tokens, i + 1, vocabulary, threshold)
        if match is None or (later is not None and later[2] > match[2]):
            # no match here, or starting one word later fits better ("the met forming")
            out.append(tokens[i])
            i += 1
            continue
        n, term, similarity = match
        heard = " ".join(tokens[i : i + n])
        trailing = re.search(r"\W*$", heard).group()  # keep the comma or full stop
        out.append(term + trailing)
        corrections.append(Correction(segment.timestamp, heard.rstrip(trailing) if trailing else heard, term, similarity))
        i += n
    return Segment(segment.start, segment.speaker, " ".join(out)), corrections


def correct(
    segments: list[Segment], vocabulary: list[str], threshold: float = THRESHOLD
) -> tuple[list[Segment], list[Correction]]:
    """Return the corrected transcript and a log of every change made."""
    corrected, log = [], []
    for segment in segments:
        new_segment, changes = correct_segment(segment, vocabulary, threshold)
        corrected.append(new_segment)
        log += changes
    return corrected, log


def main() -> None:
    reference, raw = load("reference.txt"), transcribe("consult.wav")
    corrected, log = correct(raw, load_vocabulary())
    for c in log:
        print(f"[{c.timestamp}] {c.heard!r} -> {c.replaced_with!r} (similarity {c.similarity:.2f})")
    print()
    report("before correction", reference, raw)
    report("after correction", reference, corrected)


if __name__ == "__main__":
    main()
