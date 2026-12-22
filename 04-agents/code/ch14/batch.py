"""Work nobody is waiting for: price it at the batch rate.

Run from the code/ folder:  python -m ch14.batch
"""

from .harness import FINAL, run_mix
from .meter import BATCH_DISCOUNT, LARGE, PRICES, cost_of
from common.llm import estimate_tokens

SUMMARY_OUTPUT_TOKENS = 120  # a three-line quality note per ticket (illustration)
TICKETS_PER_NIGHT = 12_000


def main() -> None:
    results = run_mix(FINAL)
    # The nightly job reads each finished conversation and writes a short quality note.
    transcript_tokens = [sum(estimate_tokens(str(m.get("content", ""))) for m in r.run.messages) + 400 for r in results]
    average_in = sum(transcript_tokens) / len(transcript_tokens)
    standard = cost_of(LARGE, int(average_in), 0, 0, SUMMARY_OUTPUT_TOKENS)
    batch = cost_of(LARGE, int(average_in), 0, 0, SUMMARY_OUTPUT_TOKENS, batch=True)
    p = PRICES[LARGE]
    print(f"model {LARGE}: ${p.input:.2f} in / ${p.output:.2f} out per million tokens; batch discount {BATCH_DISCOUNT:.0%}")
    print(f"average job: {average_in:.0f} input tokens, {SUMMARY_OUTPUT_TOKENS} output tokens")
    print(f"per ticket:  standard ${standard:.5f}   batch ${batch:.5f}")
    print(f"per night ({TICKETS_PER_NIGHT:,} tickets):  standard ${standard * TICKETS_PER_NIGHT:.2f}   batch ${batch * TICKETS_PER_NIGHT:.2f}")


if __name__ == "__main__":
    main()
