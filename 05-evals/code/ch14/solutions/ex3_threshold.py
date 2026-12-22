"""Exercise 3: choose the near-duplicate threshold from the data.

Run with `python -m ch14.solutions.ex3_threshold` (takes about 10 seconds).
"""

from evalkit import load_cases

from ..overlap import DATA, closest

if __name__ == "__main__":
    train = load_cases(DATA / "train.jsonl")
    first_split = closest(train, load_cases(DATA / "test_first_split.jsonl"))
    clean = closest(train, [c for c in load_cases(DATA / "test.jsonl") if "in-distribution" in c.tags])
    print(f"{'threshold':>9}{'flagged in first split':>24}{'flagged in clean set':>22}")
    for threshold in (0.5, 0.6, 0.7, 0.8, 0.9, 0.95):
        print(f"{threshold:>9.2f}{sum(s >= threshold for s in first_split):>24}{sum(s >= threshold for s in clean):>22}")
    print("At 0.7 and 0.8 the checker flags the 14 real leaks and nothing else.")
