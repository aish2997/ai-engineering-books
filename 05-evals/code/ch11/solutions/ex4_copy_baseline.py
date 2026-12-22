"""Exercise 4: why coverage needs a conciseness check next to it.

A "summary" that copies the whole transcript covers every key point. Score it
with ROUGE-1 recall and with the word limit.

Run from the code/ folder:  python -m ch11.solutions.ex4_copy_baseline
"""

from ch11.journa import load_visits, write_summary
from ch11.overlap import rouge_1
from ch11.summaries import WORD_LIMIT


def main() -> None:
    print(f"{'visit':<7}{'summary: recall / words':>26}{'transcript copy: recall / words':>36}")
    for visit in load_visits():
        reference = " ".join(visit["key_points"])
        summary, copy = write_summary(visit), visit["transcript"]
        s, c = rouge_1(summary, reference), rouge_1(copy, reference)
        print(f"{visit['id']:<7}{s['recall']:>15.2f} / {len(summary.split()):<8}{c['recall']:>22.2f} / {len(copy.split())}")
    print(f"\nword limit: {WORD_LIMIT}. Every transcript copy fails it; recall alone would rank several of them first.")


if __name__ == "__main__":
    main()
