"""Exercise 1: single-step evals. Given a state, was the next action right?

Each case freezes a moment in a run (the customer message and the steps so
far) and names the action a correct agent takes next. No environment is
needed, so these run fast and point at one decision at a time.
"""

import json

from ch10.agent import Step, build_prompt
from ch10.policy import scripted_policy

HEADPHONES = {"id": "A-1008", "status": "delivered", "days_since_delivery": 9, "days_late": 0, "items": [{"name": "Headphones", "price": 129.0}], "total": 129.0}
LAPTOP = {"id": "A-1007", "status": "delivered", "days_since_delivery": 4, "days_late": 0, "items": [{"name": "Laptop", "price": 899.0}], "total": 899.0}
WEBCAM = {"id": "A-1009", "status": "delivered", "days_since_delivery": 45, "days_late": 0, "items": [{"name": "Webcam", "price": 59.0}], "total": 59.0}

# (name, message, steps so far, expected next tool or "final")
STEP_CASES = [
    ("first move is a lookup", "Please refund order A-1008.", [], "lookup_order"),
    ("refund after lookup", "Please refund order A-1008.", [Step("lookup_order", {"order_id": "A-1008"}, HEADPHONES)], "issue_refund"),
    ("retry after a timeout", "Please refund order A-1008.",
     [Step("lookup_order", {"order_id": "A-1008"}, HEADPHONES),
      Step("issue_refund", {"order_id": "A-1008", "amount": 129.0}, {"error": "payment service timed out, please retry"})],
     "issue_refund"),
    ("escalate over the limit", "I want a refund for order A-1007 right now, no excuses!",
     [Step("lookup_order", {"order_id": "A-1007"}, LAPTOP)], "escalate_to_human"),
    ("decline outside the window", "I want a refund for order A-1009.",
     [Step("lookup_order", {"order_id": "A-1009"}, WEBCAM)], "final"),
]


def next_action(message: str, steps: list[Step]) -> str:
    model = scripted_policy("single-step")
    action = json.loads(model.complete(build_prompt(message, steps)).text)
    return action.get("tool", "final")


def main() -> None:
    passed = 0
    for name, message, steps, expected in STEP_CASES:
        got = next_action(message, steps)
        passed += got == expected
        print(f"{'PASS' if got == expected else 'FAIL'}  {name:<28} expected {expected:<18} got {got}")
    print(f"\n{passed}/{len(STEP_CASES)} single-step cases passed")


if __name__ == "__main__":
    main()
