"""The whole pipeline, three ways.  python -m ch11.pipeline"""

from __future__ import annotations

from .confirm import finalise, load_decisions
from .correct import correct
from .extract import differences, extract, load_gold
from .transcribe import transcribe
from .transcript import load, load_vocabulary
from .wer import key_term_errors, word_error_rate


def run(use_vocabulary: bool, use_confirmation: bool) -> tuple[float, int, list[str]]:
    reference, vocabulary = load("reference.txt"), load_vocabulary()
    segments = transcribe("consult.wav")  # stage 2 (stand-in)
    if use_vocabulary:
        segments, _ = correct(segments, vocabulary)  # stage 3
    record = extract(segments)  # stage 4 (scripted model)
    if use_confirmation:
        record = finalise(record, load_decisions())  # stage 5 (clinician decisions from a file)
    wer = word_error_rate(reference, segments).wer
    lost = len(key_term_errors(reference, segments, vocabulary)[1])
    return wer, lost, differences(record, load_gold())


def main() -> None:
    configurations = [
        ("transcribe, extract", False, False),
        ("+ vocabulary correction", True, False),
        ("+ clinician confirmation", True, True),
    ]
    print(f"{'pipeline':<26} {'WER':>5} {'names lost':>11} {'record errors':>14}")
    details = []
    for name, vocabulary, confirmation in configurations:
        wer, lost, problems = run(vocabulary, confirmation)
        print(f"{name:<26} {wer:>5.1%} {lost:>11} {len(problems):>14}")
        details.append((name, problems))
    for name, problems in details:
        print(f"\n{name}:")
        for problem in problems or ["record matches the signed-off record"]:
            print(f"  {problem}")


if __name__ == "__main__":
    main()
