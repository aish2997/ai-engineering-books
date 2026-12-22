"""A retried write must not happen twice.

    python -m ch03.idempotency

The first refund call times out after the money has moved (we simulate the lost
reply), so the agent calls again. With the REST tool the customer is paid twice.
With the redesigned tool the second call returns the first refund.
"""

from __future__ import annotations

from agentkit import execute
from common import call
from worlds.helpline import HelplineWorld

from ch03.rest_tools import ShopApi
from ch03.tools import HelplineTools


def main() -> None:
    world = HelplineWorld()
    rest = {t.name: t for t in ShopApi(world).tools()}
    refund = call("post_refunds", order_id=88005, line_item_id=880052, amount=1500, reason="unopened return")
    for attempt in (1, 2):
        print(f"REST attempt {attempt}:", execute(rest, refund)[0])
    print("refunds on A-1005:", [r["amount"] for r in world.refunds], "\n")

    world = HelplineWorld()
    new = {t.name: t for t in HelplineTools(world).tools()}
    refund = call("refund_item", order_id="A-1005", sku="PAD-02", reason="changed_mind")
    for attempt in (1, 2):
        print(f"redesigned attempt {attempt}:", execute(new, refund)[0])
    print("refunds on A-1005:", [r["amount"] for r in world.refunds])


if __name__ == "__main__":
    main()
