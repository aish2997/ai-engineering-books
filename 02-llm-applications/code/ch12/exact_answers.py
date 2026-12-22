"""Problems with one exact answer belong in code.  python -m ch12.exact_answers

Three small Helpline tasks, each done with ordinary code, and one of them also
done by a (scripted) model to show the kind of slip that code never makes.
"""

from __future__ import annotations

import re
from datetime import date
from decimal import ROUND_HALF_UP, Decimal

from common import ScriptedModel, get_model

ORDER_ID = re.compile(r"\bA-\d{4}\b", re.IGNORECASE)
KNOWN_ORDERS = {"A-1001": "shipped", "A-1002": "processing", "A-2917": "delivered"}

RETURN_WINDOW_DAYS = 30
RESTOCKING_FEE = Decimal("0.15")
APPROVAL_LIMIT = Decimal("200")


def find_order_ids(text: str) -> list[str]:
    """Parsing: a regular expression, not a model call."""
    return [match.upper() for match in ORDER_ID.findall(text)]


def order_status(order_id: str) -> str | None:
    """Lookup: a dictionary here, a database query in production."""
    return KNOWN_ORDERS.get(order_id)


def refund_quote(price: Decimal, delivered: date, today: date, opened: bool) -> dict:
    """Arithmetic and policy rules: the shop's return policy as code."""
    days = (today - delivered).days
    if days > RETURN_WINDOW_DAYS:
        return {"eligible": False, "reason": f"delivered {days} days ago; the window is {RETURN_WINDOW_DAYS} days"}
    fee = (price * RESTOCKING_FEE).quantize(Decimal("0.01"), ROUND_HALF_UP) if opened else Decimal("0.00")
    refund = price - fee
    return {"eligible": True, "fee": fee, "refund": refund, "needs_approval": refund > APPROVAL_LIMIT}


# The scripted model truncates instead of rounding, and forgets the approval rule.
# A live model usually gets this sum right, and now and then does not; you cannot
# tell which from the reply.
_model = get_model(
    ScriptedModel(
        [("249.99", "The restocking fee is 15% of $249.99 = $37.49, so the refund is $212.50. "
                    "It will arrive within 5 business days.")]
    )
)


def main() -> None:
    ticket = "hi, order a-2917 arrived last week (not A-29170!) and I opened it. can I send it back?"
    ids = find_order_ids(ticket)
    print(f"order ids found: {ids}")
    print(f"status of {ids[0]}: {order_status(ids[0])}")
    print(f"status of A-9999: {order_status('A-9999')}")

    quote = refund_quote(Decimal("249.99"), delivered=date(2026, 11, 20), today=date(2026, 12, 1), opened=True)
    print(f"code:  fee ${quote['fee']}, refund ${quote['refund']}, needs approval: {quote['needs_approval']}")
    late = refund_quote(Decimal("249.99"), delivered=date(2026, 10, 20), today=date(2026, 12, 1), opened=True)
    print(f"code:  {late}")

    reply = _model.complete("An opened item cost $249.99 and was delivered 11 days ago. What is the refund?")
    print(f"model: {reply.text}")
    said = [Decimal(x) for x in re.findall(r"\$(\d+\.\d\d)", reply.text)]
    print(f"check: model said fee ${said[1]}; code says ${quote['fee']}; match: {said[1] == quote['fee']}")


if __name__ == "__main__":
    main()
