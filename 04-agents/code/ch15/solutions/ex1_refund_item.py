"""Exercise 1: a refund tool where the model does not choose the amount.

Run from the code/ folder:  python -m ch15.solutions.ex1_refund_item
"""

from agentkit import ToolError, execute, tool
from common import call
from worlds.helpline import REFUND_LIMIT, RESTOCKING_FEE, RETURN_WINDOW_DAYS, HelplineWorld, days_since_delivery


def make_refund_item(world: HelplineWorld, customer: str):
    @tool
    def refund_item(order_id: str, sku: str) -> dict:
        """Refund one item of one of the customer's orders. The shop works out the amount."""
        order = world.orders.get(order_id)
        if order is None or order["customer"] != customer:
            raise ToolError(f"no order with id {order_id}")
        item = next((i for i in order["items"] if i["sku"] == sku), None)
        if item is None:
            raise ToolError(f"order {order_id} has no item {sku}; items are {[i['sku'] for i in order['items']]}")
        days = days_since_delivery(order)
        if days is None or days > RETURN_WINDOW_DAYS:
            raise ToolError("outside the return window; use escalate_to_human")
        amount = round(item["price"] * (1 - RESTOCKING_FEE if item["opened"] else 1), 2)
        if amount > REFUND_LIMIT:
            raise ToolError(f"refunds over ${REFUND_LIMIT:.0f} need a human; use escalate_to_human")
        return world.issue_refund(order_id, amount, f"return of {sku}")

    return refund_item


def main() -> None:
    world = HelplineWorld()
    tools = {"refund_item": make_refund_item(world, "omar@example.com")}
    for tc in [
        call("refund_item", order_id="A-1005", sku="CBL-09"),  # opened cable: fee applied by code
        call("refund_item", order_id="A-1005", sku="CBL-09", amount=116.50),  # the model tries to name an amount
        call("refund_item", order_id="A-1001", sku="MOU-01"),  # someone else's order
    ]:
        print(tc.args, "->", execute(tools, tc)[0])
    print("refunds:", world.snapshot()["refunds"])
    print("The amount, the fee, the window and the owner are all decided by code. An injected")
    print("instruction can at most trigger a refund the acting customer was entitled to anyway.")


if __name__ == "__main__":
    main()
