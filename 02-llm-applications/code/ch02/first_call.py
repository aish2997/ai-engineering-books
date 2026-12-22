"""The case: one shipping question, without and then with a system prompt.

Run from the code/ folder:  python -m ch02.first_call
"""

from ch02.helpline import SYSTEM, helpline_model
from common import Reply, user

QUESTION = "How long does standard shipping take?"


def show(label: str, reply: Reply) -> None:
    print(f"--- {label}")
    print(f"text:        {reply.text}")
    print(f"stop_reason: {reply.stop_reason}")
    print(f"usage:       {reply.input_tokens} input tokens, {reply.output_tokens} output tokens")
    print(f"model:       {reply.model}\n")


def main() -> None:
    model = helpline_model()
    messages = [user(QUESTION)]

    show("no system prompt", model.chat(messages))
    show("policy in the system prompt", model.chat(messages, system=SYSTEM))


if __name__ == "__main__":
    main()
