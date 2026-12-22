"""Streaming: the same reply, delivered as it is generated.

Run from the code/ folder:  python -m ch02.streaming
"""

from ch02.helpline import SYSTEM, helpline_model
from common import user

# Illustrative speeds, not measurements of any model: time until the first
# token arrives, and tokens generated per second after that.
FIRST_TOKEN_SECONDS = 0.6
TOKENS_PER_SECOND = 60


def main() -> None:
    model = helpline_model()
    messages = [user("What is your return policy?")]

    chunks = []
    for chunk in model.stream(messages, system=SYSTEM):
        chunks.append(chunk)  # a real UI would append each chunk to the page here
    reply = model.last_reply  # the full reply, with usage and stop reason, exists only at the end

    print(f"{len(chunks)} chunks; the first five: {chunks[:5]}")
    print(f"joined: {''.join(chunks)[:70]}...")
    print(f"stop_reason: {reply.stop_reason}; usage: {reply.input_tokens} in, {reply.output_tokens} out")

    total = FIRST_TOKEN_SECONDS + reply.output_tokens / TOKENS_PER_SECOND
    print(f"\nAt {TOKENS_PER_SECOND} tokens/second with {FIRST_TOKEN_SECONDS}s to the first token:")
    print(f"  without streaming the user sees nothing for {total:.1f}s, then everything")
    print(f"  with streaming the user sees the first words after {FIRST_TOKEN_SECONDS}s and the last at {total:.1f}s")
    long_answer_tokens = 800
    print(f"  for an {long_answer_tokens}-token answer the same gap is "
          f"{FIRST_TOKEN_SECONDS + long_answer_tokens / TOKENS_PER_SECOND:.1f}s against {FIRST_TOKEN_SECONDS}s")


if __name__ == "__main__":
    main()
