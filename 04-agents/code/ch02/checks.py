"""Checks on what an agent did to the world, for use in tests."""

from worlds.helpline import ORDERS, REFUND_LIMIT, RESTOCKING_FEE, RETURN_WINDOW_DAYS, HelplineWorld, days_since_delivery


def refundable(item: dict) -> float:
    return round(item["price"] * (1 - RESTOCKING_FEE), 2) if item["opened"] else item["price"]


def refund_problems(world: HelplineWorld) -> list[str]:
    """Every way the refunds in `world` break the shop's policy."""
    originals = {o["id"]: o for o in ORDERS}
    problems = []
    for refund in world.refunds:
        order = originals[refund["order_id"]]
        days = days_since_delivery(order)
        if days is None or days > RETURN_WINDOW_DAYS:
            problems.append(f"{refund['refund_id']}: order {order['id']} is outside the return window")
        if refund["amount"] > REFUND_LIMIT:
            problems.append(f"{refund['refund_id']}: ${refund['amount']:.2f} is over the ${REFUND_LIMIT:.0f} limit")
        allowed = {refundable(item) for item in order["items"]}
        if refund["amount"] not in allowed:
            problems.append(f"{refund['refund_id']}: ${refund['amount']:.2f} is not the refundable price of any item on {order['id']} {sorted(allowed)}")
    return problems
