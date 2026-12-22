"""Step 1: send the full history every turn and watch the request grow.

Run from the code/ folder:  python -m ch07.growth
"""

from ch07.chat import run_chat
from ch07.strategies import Full


def main() -> None:
    run = run_chat(Full())
    print("turn  input tokens  cumulative input")
    total = 0
    for log in run.logs:
        total += log.input_tokens
        if log.turn == 1 or log.turn % 10 == 0:
            print(f"{log.turn:>4}  {log.input_tokens:>12,}  {total:>16,}")
    first, last = run.logs[0].input_tokens, run.logs[-1].input_tokens
    print(f"\nturn 60 costs {last / first:.1f}x the input of turn 1")
    print(f"the 60 turns contain {sum(l.output_tokens for l in run.logs):,} tokens of replies, "
          f"but the model was sent {run.input_tokens:,} input tokens in total")

    print("\nSame chat against a model with a 2,000-token context window:")
    limited = run_chat(Full(), context_limit=2000)
    print(f"  completed {len(limited.logs)} turns, then: {limited.error}")


if __name__ == "__main__":
    main()
