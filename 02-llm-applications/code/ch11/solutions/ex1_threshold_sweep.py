"""Exercise 1: how does the similarity threshold trade fixes against damage?

python -m ch11.solutions.ex1_threshold_sweep
"""

from __future__ import annotations

from ..correct import correct
from ..transcribe import transcribe
from ..transcript import load_vocabulary

# The two changes a human checker agrees with.
WANTED = {("met forming", "metformin"), ("hydroxy zeen", "hydroxyzine")}


def main() -> None:
    raw, vocabulary = transcribe("consult.wav"), load_vocabulary()
    print(f"{'threshold':>9} {'right fixes':>12} {'wrong changes':>14}  example of a wrong change")
    for threshold in (0.55, 0.60, 0.65, 0.70, 0.80, 0.90, 0.96):
        _, log = correct(raw, vocabulary, threshold)
        changes = [(c.heard, c.replaced_with) for c in log]
        wrong = [c for c in changes if c not in WANTED]
        example = f"{wrong[0][0]!r} -> {wrong[0][1]!r}" if wrong else ""
        print(f"{threshold:>9.2f} {len(changes) - len(wrong):>12} {len(wrong):>14}  {example}")
    print("A low threshold rewrites ordinary speech into medicine names, which is worse than")
    print("the errors it set out to fix. Tune the threshold on transcripts you have checked,")
    print("and log every change so that a reviewer can see it.")


if __name__ == "__main__":
    main()
