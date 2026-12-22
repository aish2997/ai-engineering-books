"""Read the stop reason before you use the text.

Run from the code/ folder:  python -m ch02.stop_reasons
"""

from ch02.helpline import SYSTEM, scripted_helpline
from ch02.sim import CappedModel
from common import Reply, ScriptedModel, call, user


def decide(reply: Reply) -> str:
    """What the calling code should do with this reply."""
    match reply.stop_reason:
        case "end_turn":
            return "use the text: the model finished"
        case "max_tokens":
            return "do not present as complete: the output limit cut it off; raise the limit or ask for a shorter answer"
        case "tool_use":
            return "run the requested tool and send the result back (chapter 5)"
        case "refusal":
            return "show a fallback message and hand over to a person; sending the same request again will not help"
        case _:
            return f"unknown stop reason {reply.stop_reason!r}: log it and treat the reply as unusable"


def main() -> None:
    question = [user("What is your return policy?")]

    full = CappedModel(scripted_helpline()).chat(question, system=SYSTEM)
    cut = CappedModel(scripted_helpline()).chat(question, system=SYSTEM, max_tokens=30)
    scripted = ScriptedModel.replay(
        [
            call("lookup_order", order_id="A-1001"),
            Reply(text="", stop_reason="refusal"),
            Reply(text="One moment", stop_reason="pause_turn"),
        ]
    )
    replies = [full, cut] + [scripted.chat(question) for _ in range(3)]

    for reply in replies:
        print(f"stop_reason: {reply.stop_reason}  ({reply.output_tokens} output tokens)")
        print(f"  text:   {reply.text!r}")
        print(f"  action: {decide(reply)}\n")


if __name__ == "__main__":
    main()
