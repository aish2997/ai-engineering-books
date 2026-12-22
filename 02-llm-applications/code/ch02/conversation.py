"""The API is stateless: a conversation is a list that you resend.

Run from the code/ folder:  python -m ch02.conversation
"""

from ch02.helpline import SYSTEM, helpline_model
from common import Message, assistant, user

TURNS = ["How long does standard shipping take?", "And express?", "Does that include Canada?"]


def main() -> None:
    model = helpline_model()

    print("Each question sent on its own:")
    for question in TURNS:
        reply = model.chat([user(question)], system=SYSTEM)
        print(f"  user: {question}\n  assistant: {reply.text}   [{reply.input_tokens} input tokens]")

    print("\nThe same questions, resending the whole conversation each time:")
    messages: list[Message] = []
    for question in TURNS:
        messages.append(user(question))
        reply = model.chat(messages, system=SYSTEM)
        messages.append(assistant(reply))
        print(f"  user: {question}\n  assistant: {reply.text}   [{reply.input_tokens} input tokens]")

    print(f"\nThe list after three turns has {len(messages)} messages:")
    for message in messages:
        print(f"  {message['role']:<9} {message['content'][:60]}")


if __name__ == "__main__":
    main()
