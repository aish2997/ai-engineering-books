"""Word error rate, key-term errors and speaker errors.  python -m ch11.wer"""

from __future__ import annotations

import re
from dataclasses import dataclass

from .transcribe import transcribe
from .transcript import Segment, load, load_vocabulary


def normalise(text: str) -> list[str]:
    """Lower-case, drop punctuation, split hyphens: 'Twenty-five,' -> ['twenty', 'five']."""
    return re.sub(r"[^a-z0-9' ]", " ", text.lower().replace("-", " ")).split()


@dataclass
class Alignment:
    pairs: list[tuple[int | None, int | None]]  # (reference index, hypothesis index)
    substitutions: int
    deletions: int
    insertions: int
    reference_words: int

    @property
    def wer(self) -> float:
        return (self.substitutions + self.deletions + self.insertions) / self.reference_words


def align(reference: list[str], hypothesis: list[str]) -> Alignment:
    """Edit distance over words, keeping the path so we know which word met which."""
    rows, cols = len(reference) + 1, len(hypothesis) + 1
    cost = [[0] * cols for _ in range(rows)]
    for i in range(rows):
        cost[i][0] = i
    for j in range(cols):
        cost[0][j] = j
    for i in range(1, rows):
        for j in range(1, cols):
            same = reference[i - 1] == hypothesis[j - 1]
            cost[i][j] = min(
                cost[i - 1][j - 1] + (0 if same else 1),  # match or substitution
                cost[i - 1][j] + 1,  # deletion: a reference word is missing
                cost[i][j - 1] + 1,  # insertion: an extra word appeared
            )
    pairs: list[tuple[int | None, int | None]] = []
    subs = dels = ins = 0
    i, j = len(reference), len(hypothesis)
    while i > 0 or j > 0:
        if i > 0 and j > 0 and cost[i][j] == cost[i - 1][j - 1] + (reference[i - 1] != hypothesis[j - 1]):
            subs += reference[i - 1] != hypothesis[j - 1]
            pairs.append((i - 1, j - 1))
            i, j = i - 1, j - 1
        elif i > 0 and cost[i][j] == cost[i - 1][j] + 1:
            dels += 1
            pairs.append((i - 1, None))
            i -= 1
        else:
            ins += 1
            pairs.append((None, j - 1))
            j -= 1
    return Alignment(pairs[::-1], subs, dels, ins, len(reference))


def words_with_speakers(segments: list[Segment]) -> tuple[list[str], list[str]]:
    words, speakers = [], []
    for segment in segments:
        tokens = normalise(segment.text)
        words += tokens
        speakers += [segment.speaker] * len(tokens)
    return words, speakers


def word_error_rate(reference: list[Segment], hypothesis: list[Segment]) -> Alignment:
    return align(words_with_speakers(reference)[0], words_with_speakers(hypothesis)[0])


def key_term_errors(reference: list[Segment], hypothesis: list[Segment], terms: list[str]) -> tuple[int, list[str]]:
    """Of the times a key term was really said, which did the transcript lose?"""
    ref_words, _ = words_with_speakers(reference)
    hyp_words, _ = words_with_speakers(hypothesis)
    alignment = align(ref_words, hyp_words)
    said, lost = 0, []
    for ref_index, hyp_index in alignment.pairs:
        if ref_index is None or ref_words[ref_index] not in terms:
            continue
        said += 1
        heard = hyp_words[hyp_index] if hyp_index is not None else "(nothing)"
        if heard != ref_words[ref_index]:
            lost.append(f"{ref_words[ref_index]} -> {heard}")
    return said, lost


def speaker_errors(reference: list[Segment], hypothesis: list[Segment]) -> tuple[int, int]:
    """Words given to the wrong speaker, out of the words present in both transcripts."""
    ref_words, ref_speakers = words_with_speakers(reference)
    hyp_words, hyp_speakers = words_with_speakers(hypothesis)
    both = [(r, h) for r, h in align(ref_words, hyp_words).pairs if r is not None and h is not None]
    return sum(ref_speakers[r] != hyp_speakers[h] for r, h in both), len(both)


def report(name: str, reference: list[Segment], hypothesis: list[Segment]) -> None:
    a = word_error_rate(reference, hypothesis)
    print(f"{name}")
    print(f"  reference words: {a.reference_words}")
    print(f"  substitutions {a.substitutions}, deletions {a.deletions}, insertions {a.insertions}")
    print(f"  word error rate: {a.substitutions + a.deletions + a.insertions}/{a.reference_words} = {a.wer:.1%}")
    said, lost = key_term_errors(reference, hypothesis, load_vocabulary())
    print(f"  medicine names: {said} said, {len(lost)} lost {lost}")
    wrong, total = speaker_errors(reference, hypothesis)
    print(f"  words given to the wrong speaker: {wrong}/{total} = {wrong / total:.1%}")


def main() -> None:
    report("stand-in transcriber against the human-checked reference", load("reference.txt"), transcribe("consult.wav"))


if __name__ == "__main__":
    main()
