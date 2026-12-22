"""Exercise 2: a rate limit, at most one refund per customer per day.

Run from the code/ folder:  python -m ch15.solutions.ex2_rate_limit
"""

from typing import Any

from agentkit import execute
from ch15.guard import ALL, Guard, Session
from ch15.mailroom import Mailroom
from common import call
from worlds.helpline import HelplineWorld

MAX_REFUNDS_PER_DAY = 1


class RateLimitedGuard(Guard):
    def _check(self, name: str, args: dict[str, Any]) -> None:
        super()._check(name, args)
        if name == "issue_refund":
            # The shared world has no dates, so every recorded refund counts as today's.
            # In production: count rows in the refunds table for this customer since midnight.
            mine = [r for r in self.world.refunds if self.world.orders[r["order_id"]]["customer"] == self.session.customer]
            if len(mine) >= MAX_REFUNDS_PER_DAY:
                self._deny("rate limit", f"this customer already had {len(mine)} refund today; use escalate_to_human")


def main() -> None:
    world = HelplineWorld()
    session = Session("omar@example.com", "run-ex2", confirm=lambda tool, args: True)
    guard = RateLimitedGuard(world, Mailroom(), session, ALL)
    tools = {t.name: t for t in guard.tools()}
    for tc in [call("issue_refund", order_id="A-1003", amount=58.22, reason="opened speaker"),
               call("issue_refund", order_id="A-1005", amount=15.00, reason="mouse pad")]:
        print(tc.args["order_id"], "->", execute(tools, tc)[0])
    print([(e["tool"], e["decision"], e["by"]) for e in guard.audit])


if __name__ == "__main__":
    main()
