"""When does "paste everything" stop working? Arithmetic, no model calls.

Run from the code/ folder:  python -m ch01.scale

The filing size, the retrieved-context size and the traffic are the book's
illustration. The context window and the price are claude-opus-5-5's, from
the provider's documentation as checked on 13 December 2026.
"""

from __future__ import annotations

from .stages import dollars

CONTEXT_WINDOW = 1_000_000  # tokens
FILING_TOKENS = 30_000  # one real quarterly filing, roughly
RETRIEVED_TOKENS = 5 * 400  # five passages of about 400 tokens
QUESTIONS_PER_DAY = 2_000


def main() -> None:
    print(f"{'filings':>8s} {'corpus tokens':>14s}  {'fits in window':14s} {'$ per question':>14s} {'$ per day':>10s}")
    for filings in [1, 5, 20, 33, 100, 5_000]:
        tokens = filings * FILING_TOKENS
        fits = tokens <= CONTEXT_WINDOW
        per_question = f"{dollars(tokens):14.3f}" if fits else f"{'-':>14s}"
        per_day = f"{dollars(tokens) * QUESTIONS_PER_DAY:10,.0f}" if fits else f"{'-':>10s}"
        print(f"{filings:8,d} {tokens:14,d}  {'yes' if fits else 'no':14s} {per_question} {per_day}")
    print()
    print(f"retrieval, any corpus size: {RETRIEVED_TOKENS:,} tokens of context, "
          f"${dollars(RETRIEVED_TOKENS):.3f} per question, "
          f"${dollars(RETRIEVED_TOKENS) * QUESTIONS_PER_DAY:,.0f} per day")


if __name__ == "__main__":
    main()
