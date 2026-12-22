"""Exercise 2: add an order_status route that is a workflow, not an agent.

The steps never vary (find the id, look the order up, describe it), so code
runs them: one model call to extract the id, one to word the answer.

Run from the code/ folder:  python -m ch01.solutions.ex2_order_status_route
"""

import json
import re

from agentkit import ToolError
from ch01 import route
from common import Message, ScriptedModel, get_model, user
from worlds.helpline import HelplineWorld

ROUTES = [*route.ROUTES, "order_status"]
CLASSIFY_SYSTEM = route.CLASSIFY_SYSTEM.replace(
    "other (anything else)", "order_status (asks where one order is and gives an order id), other (anything else)"
)
EXTRACT_SYSTEM = 'Extract the order id. Reply with JSON only: {"order_id": string or null}.'
STATUS_SYSTEM = "Tell the customer the status of their order in one or two sentences, using only the order record below."


def classify(model, message: str) -> str:
    label = model.chat([user(message)], system=CLASSIFY_SYSTEM).text.strip()
    return label if label in ROUTES else "other"


def order_status(model, world: HelplineWorld, message: str) -> str:
    order_id = json.loads(model.chat([user(message)], system=EXTRACT_SYSTEM).text).get("order_id")
    try:
        order = world.lookup_order(order_id)
    except ToolError as exc:
        return f"I could not find that order ({exc}). Could you check the order number?"
    return model.chat([user(json.dumps(order))], system=STATUS_SYSTEM).text


def scripted(messages: list[Message], system: str, tools: list[dict]) -> str:
    text = messages[-1]["content"]
    found = re.search(r"A-\d{4}", text)
    if system == CLASSIFY_SYSTEM:
        if found and "where" in text.lower():
            return "order_status"
        return route.scripted_classifier(messages, system, tools)
    if system == EXTRACT_SYSTEM:
        return json.dumps({"order_id": found.group(0) if found else None})
    order = json.loads(text)
    return f"Order {order['id']} is {order['status']}. You can follow it under Account > Orders."


def main() -> None:
    world = HelplineWorld()
    model = get_model(ScriptedModel(scripted))
    for message in ["Where is my order A-1002?", "Where is order A-7777?", "Do you ship to Germany?"]:
        label = classify(model, message)
        reply = order_status(model, world, message) if label == "order_status" else "(handled by the existing routes)"
        print(f"{message}\n  route: {label}\n  reply: {reply}")
    print("model calls:", len(model.calls))


if __name__ == "__main__":
    main()
