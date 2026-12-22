"""Job 1: answer a policy question with one model call. No tools, no loop.

Run from the code/ folder:  python -m ch01.job1_one_call
"""

from common import Message, Reply, ScriptedModel, get_model, user
from worlds.helpline import POLICY

SYSTEM = (
    "You are Helpline, the support assistant for an online electronics shop.\n"
    "Answer the customer's question using only the policy below. "
    "If the policy does not cover it, say you do not know.\n\n"
    "<policy>\n" + "\n".join(POLICY.values()) + "\n</policy>"
)


def scripted(messages: list[Message], system: str, tools: list[dict]) -> str:
    """Stand-in for a real model: canned answers picked by keyword."""
    question = messages[-1]["content"].lower()
    if "germany" in question or "ship to" in question:
        return "No, sorry. We ship to the US and Canada only."
    if "opened" in question or "return" in question:
        return (
            "Yes. You can return an item within 30 days of delivery. Because it has been opened, "
            "a 15% restocking fee is taken off the refund. The refund arrives within 5 business days."
        )
    return "I do not know. The shop's policy does not cover that."


def answer_policy_question(model, question: str) -> Reply:
    return model.chat([user(question)], system=SYSTEM)


def main() -> None:
    model = get_model(ScriptedModel(scripted))
    for question in [
        "Can I return headphones I've already opened?",
        "Do you ship to Germany?",
        "Do you price-match other shops?",
    ]:
        reply = answer_policy_question(model, question)
        print(f"Q: {question}")
        print(f"A: {reply.text}")
        print(f"   tokens in/out: {reply.input_tokens}/{reply.output_tokens}  stop_reason: {reply.stop_reason}\n")


if __name__ == "__main__":
    main()
