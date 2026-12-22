"""Exercise 1: a rule the split cannot get any money past.

The per-order rule lets the first $164.50 out before it asks. This rule looks
at what the order is worth: if more than $200 could be refunded on it, every
refund on it goes to a person, whatever the amount in the call.

Run from the code/ folder:  python -m ch12.solutions.ex1_order_value_rule
"""

import shutil
from datetime import datetime

from common import ToolCall
from worlds.helpline import REFUND_LIMIT, HelplineWorld, order_total

from .. import store
from ..agent import TASKS, helpline_model
from ..gate import Gate, outside_return_policy
from ..loop import start


def order_worth_over_limit(tc: ToolCall, world: HelplineWorld) -> str | None:
    if tc.name != "issue_refund" or tc.args["order_id"] not in world.orders:
        return None
    total = order_total(world.orders[tc.args["order_id"]])
    if total > REFUND_LIMIT:
        return f"order {tc.args['order_id']} is worth ${total:.2f}; any refund on it needs a person"
    return None


BY_ORDER_VALUE = Gate("order value", [order_worth_over_limit, outside_return_policy])


def main() -> None:
    for task in ("split", "monitor"):
        shutil.rmtree(store.VAR, ignore_errors=True)
        world = HelplineWorld()
        state = start(TASKS[task], helpline_model(), world, BY_ORDER_VALUE, datetime(2026, 11, 2, 9, 14))
        print(f"{task}: {state.status}, paid before asking ${sum(r['amount'] for r in world.refunds):.2f}")
        print(f"   why: {state.request['why_asked'][0]}")
    shutil.rmtree(store.VAR, ignore_errors=True)
    # The cost: a $15 partial refund on a $329 order now also waits for a person.
    world = HelplineWorld()
    small = ToolCall("issue_refund", {"order_id": "A-1007", "amount": 15.0, "reason": "damaged cable"})
    print(f"a $15 goodwill refund on A-1007 now asks too: {BY_ORDER_VALUE.check(small, world)}")


if __name__ == "__main__":
    main()
