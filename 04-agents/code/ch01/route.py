"""Helpline's front door: one cheap model call classifies the message, then
your code sends it to the one-call answer, the returns workflow or the agent.

Run from the code/ folder:  python -m ch01.route
"""

import re

from ch01 import job1_one_call, job2_workflow, job3_agent
from common import Message, ScriptedModel, get_model, user
from worlds.helpline import HelplineWorld

ROUTES = ["policy_question", "return", "other"]
CLASSIFY_SYSTEM = (
    "Classify the customer message as exactly one of: policy_question (a general question about "
    "shop policy, no specific order), return (wants to return one item and gives an order id), "
    "other (anything else). Reply with the label only."
)


def classify(model, message: str) -> str:
    label = model.chat([user(message)], system=CLASSIFY_SYSTEM).text.strip()
    return label if label in ROUTES else "other"  # never trust the format


def scripted_classifier(messages: list[Message], system: str, tools: list[dict]) -> str:
    text = messages[-1]["content"].lower()
    asks_return = any(w in text for w in ("return", "take back", "send back"))
    if re.search(r"a-\d{4}", text) and asks_return and "and" not in text.split():
        return "return"
    if text.endswith("?") and "my " not in text:
        return "policy_question"
    return "other"


def handle(message: str, world: HelplineWorld) -> tuple[str, str, int]:
    """Returns (route, reply, model calls including the classifier)."""
    route = classify(get_model(ScriptedModel(scripted_classifier)), message)
    if route == "policy_question":
        reply = job1_one_call.answer_policy_question(get_model(ScriptedModel(job1_one_call.scripted)), message)
        return route, reply.text, 2
    if route == "return":
        outcome = job2_workflow.process_return(get_model(ScriptedModel(job2_workflow.scripted)), world, message)
        return route, outcome.reply, 1 + outcome.model_calls
    run = job3_agent.handle(get_model(ScriptedModel(job3_agent.scripted)), world, message)
    return route, run.final, 1 + run.model_calls


def main() -> None:
    world = HelplineWorld()
    for message in ["Do you ship to Germany?", job3_agent.STANDARD_RETURN, job3_agent.COMPLAINT]:
        route, reply, calls = handle(message, world)
        print(f"customer: {message[:70]}{'...' if len(message) > 70 else ''}")
        print(f"  route: {route}   model calls: {calls}")
        print(f"  reply: {reply[:110]}{'...' if len(reply) > 110 else ''}\n")


if __name__ == "__main__":
    main()
