"""Multi-turn eval: a simulated user talks to Helpline until the goal is met or turns run out.

Run from the code/ folder:  python -m ch11.conversation
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from common import ScriptedModel, get_model
from evalkit import Case, Score, print_report, run_eval

DATA = Path(__file__).parent / "data"
MAX_USER_TURNS = 5
DONE = "[DONE]"

Transcript = list[dict[str, str]]  # [{"role": "user" | "assistant", "text": ...}, ...]

ORDERS = {
    "48213": "Order 48213 (27-inch monitor) has shipped and will arrive on Thursday.",
    "50021": "Order 50021 (headphones) is being packed and will ship tomorrow.",
    "51200": "Order 51200 (laptop) was delivered on 12 November.",
    "51202": "Order 51202 (laptop sleeve) has shipped and will arrive on Monday.",
    "47755": "Order 47755 (tablet) was returned to us on 9 November.",
}


def render(transcript: Transcript) -> str:
    return "\n".join(f"{t['role'].capitalize()}: {t['text']}" for t in transcript)


# --- The system under test -------------------------------------------------

def _scripted_assistant(prompt: str, system: str) -> str:
    """Stand-in for the Helpline model. Its flaw: it answers from the last user
    message alone, so it forgets order numbers and repeats canned answers."""
    last = prompt.rsplit("User:", 1)[-1].lower()
    order = re.search(r"\b(\d{5})\b", last)
    if "person" in last or "human" in last:
        return "I'm sorry about that. I'm connecting you to a human agent now."
    if "address" in last:
        if order:
            return f"Done. I've updated the delivery address for order {order.group(1)}."
        return "Sure. Could you give me your order number?"
    if "refund" in last:
        return "Refunds take 5 business days after we receive the returned item."
    if "accidental" in last:
        return "Accidental damage is not covered by the warranty."
    if "warranty" in last:
        return "Every product has a 12 months warranty."
    if "start a return" in last:
        return "Go to Account > Orders, choose the item and print the return label."
    if "return" in last:
        return "You can return most items within 30 days of delivery."
    if order:
        return ORDERS.get(order.group(1), f"I can't find order {order.group(1)}.")
    return "Could you tell me a bit more about what you need?"


assistant = get_model(ScriptedModel(_scripted_assistant, name="helpline-chat"))
ASSISTANT_SYSTEM = "You are Helpline, the support assistant of an online electronics shop."


# --- The simulated user ----------------------------------------------------

USER_SYSTEM = (
    "You are playing a customer of an online electronics shop. Your goal: {goal} "
    "Write the customer's next message. Stay in character, reveal information only "
    f"when asked or when needed, and reply with {DONE} once your goal has been met."
)


def scripted_user(scenario: dict) -> ScriptedModel:
    """A scripted customer: works through `turns`, and moves on only when the
    assistant's reply contains what that turn was waiting for."""
    step = 0

    def next_message(prompt: str, system: str) -> str:
        nonlocal step
        if "Assistant:" not in prompt:
            return scenario["turns"][0]["say"]
        last_reply = prompt.rsplit("Assistant:", 1)[-1]
        if scenario["turns"][step]["expect"].lower() in last_reply.lower():
            step += 1
            return scenario["turns"][step]["say"] if step < len(scenario["turns"]) else DONE
        for trigger, reaction in scenario.get("reactions", {}).items():
            if trigger.lower() in last_reply.lower():
                return reaction
        return "That doesn't answer my question. " + scenario["turns"][step]["say"]

    return ScriptedModel(next_message, name="simulated-user")


def run_conversation(scenario: dict) -> Transcript:
    """The task function: one scenario in, one whole transcript out."""
    user = get_model(scripted_user(scenario))
    transcript: Transcript = []
    for _ in range(MAX_USER_TURNS):
        prompt = f"Conversation so far:\n{render(transcript) or '(nothing yet)'}"
        message = user.complete(prompt, system=USER_SYSTEM.format(goal=scenario["goal"])).text.strip()
        if message == DONE:
            break
        transcript.append({"role": "user", "text": message})
        reply = assistant.complete(render(transcript), system=ASSISTANT_SYSTEM).text
        transcript.append({"role": "assistant", "text": reply})
    return transcript


# --- Scorers: each looks at the whole transcript ---------------------------

def goal_completed(case: Case, transcript: Transcript) -> Score:
    """Did the assistant say everything the goal needs? Checked on the transcript,
    not taken from the simulated user's own opinion."""
    said = " ".join(t["text"] for t in transcript if t["role"] == "assistant").lower()
    missing = [fact for fact in case.expected if fact.lower() not in said]
    return Score("goal_completed", 0.0 if missing else 1.0, f"never said: {missing}" if missing else "")


def no_repeated_question(case: Case, transcript: Transcript) -> Score:
    """Consistency across turns: do not ask for an order number the user already gave."""
    given = False
    for turn in transcript:
        if turn["role"] == "user" and re.search(r"\b\d{5}\b", turn["text"]):
            given = True
        elif turn["role"] == "assistant" and given and "order number" in turn["text"].lower():
            return Score("no_repeated_question", 0.0, "asked for an order number it already had")
    return Score("no_repeated_question", 1.0)


def turns_used(case: Case, transcript: Transcript) -> Score:
    """Efficiency: user turns compared with the fewest the scenario needs."""
    needed = case.metadata["min_turns"]
    used = sum(t["role"] == "user" for t in transcript)
    return Score("turns_used", 1.0 if used <= needed else needed / used, f"{used} user turns, {needed} needed")


def load_scenarios() -> list[Case]:
    scenarios = json.loads((DATA / "conversations.json").read_text())
    return [
        Case(id=s["id"], input=s, expected=s["must_say"], tags=s["tags"], metadata={"min_turns": len(s["turns"])})
        for s in scenarios
    ]


def main() -> None:
    cases = load_scenarios()
    run = run_eval("helpline-conversations", run_conversation, cases, [goal_completed, no_repeated_question, turns_used])
    print_report(run, by_tag=True)

    recovery = run.mean("goal_completed", tag="misunderstanding")
    print(f"\nrecovery rate (goal completed after a misunderstanding): {recovery:.2f}")

    failed = run.failures("goal_completed")[0]
    print(f"\nTranscript of {failed.case.id} ({failed.score('goal_completed').reason}):")
    print(render(failed.output))


if __name__ == "__main__":
    main()
