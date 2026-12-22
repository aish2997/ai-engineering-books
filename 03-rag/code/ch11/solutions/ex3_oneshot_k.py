"""Exercise 3: can a larger top-k replace the agent?

Run from code/:  python -m ch11.solutions.ex3_oneshot_k
"""

from common import estimate_tokens
from ragkit import BM25Index, build_prompt, chunk_corpus, load_corpus

from ..compare import covered, load_multihop


def main() -> None:
    questions = [q for q in load_multihop() if q["needs"]]
    index = BM25Index(chunk_corpus(load_corpus()))
    print(f"{'k':>4} {'all passages found':>20} {'prompt tokens':>14}")
    for k in (5, 10, 20, 40, 120):
        hits = [index.search(q["question"], k=k) for q in questions]
        found = sum(covered(h, q["needs"]) for q, h in zip(questions, hits))
        tokens = sum(estimate_tokens(build_prompt(q["question"], [x.chunk for x in h])) for q, h in zip(questions, hits))
        print(f"{k:>4} {f'{found}/{len(questions)}':>20} {tokens / len(questions):>14,.0f}")


if __name__ == "__main__":
    main()
