"""Exercise 3: estimate a month of Helpline traffic on three model tiers.

Prices are Anthropic's published API prices per million tokens, read on
1 December 2026 from https://platform.claude.com/docs/en/about-claude/models/overview
The traffic figures are the book's illustration.

Run from the code/ folder:  python -m ch02.solutions.ex3_monthly_cost
"""

from ch02.cost import Price, cost_usd
from ch02.helpline import SYSTEM, scripted_helpline
from common import assistant, user

TIERS = {
    "claude-opus-5-5": Price(input=4.00, output=20.00, cached_input=0.20),
    "claude-sonnet-5-5": Price(input=2.00, output=10.00, cached_input=0.10),
    "claude-haiku-5-5": Price(input=0.10, output=0.50, cached_input=0.01),
}
CONVERSATIONS_PER_MONTH = 60_000
TURNS = ["How long does standard shipping take?", "And express?", "Does that include Canada?"]


def main() -> None:
    model = scripted_helpline()
    messages, replies = [], []
    for question in TURNS:
        messages.append(user(question))
        reply = model.chat(messages, system=SYSTEM)
        messages.append(assistant(reply))
        replies.append(reply)
    tokens_in = sum(r.input_tokens for r in replies)
    tokens_out = sum(r.output_tokens for r in replies)
    print(f"one 3-turn conversation: {tokens_in} input tokens, {tokens_out} output tokens")
    print(f"{CONVERSATIONS_PER_MONTH:,} conversations a month:")
    for name, price in TIERS.items():
        per_conversation = sum(cost_usd(r, price) for r in replies)
        print(f"  {name:<18} ${per_conversation:.6f} each  ${per_conversation * CONVERSATIONS_PER_MONTH:>9,.2f} a month")


if __name__ == "__main__":
    main()
