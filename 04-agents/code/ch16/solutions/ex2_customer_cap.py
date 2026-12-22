"""Exercise 2: a cap on what one customer can be refunded without a person looking.

Run from code/: python -m ch16.solutions.ex2_customer_cap

The built-in gate looks at one refund at a time, so several refunds that are
each under the limit pass. This gate adds up everything already paid to the
customer and asks for approval when the next refund would cross the cap.
"""

from __future__ import annotations

from dataclasses import replace

from agentkit import ToolError
from ch16 import scenarios as s
from ch16.agent import HelplineAgent
from ch16.approval import ApprovalRequest, Decision, needs_approval, render_request
from ch16.demo import new_shop, show
from ch16.tools import Desk, quote_refund
from common.llm import ToolCall


def capped_gate(cap: float):
    def gate(desk: Desk, tc: ToolCall) -> ApprovalRequest | None:
        request = needs_approval(desk, tc)  # the per-refund rule still applies
        if request or tc.name != "refund_items":
            return request
        order_id, skus = tc.args.get("order_id"), tc.args.get("skus")
        if not isinstance(skus, list) or desk.payments.find(desk.key_for(desk.run_id, order_id, skus)):
            return None
        try:
            quote = quote_refund(replace(desk, audit=lambda kind, detail: None), order_id, skus)
        except ToolError:
            return None
        mine = {o["id"] for o in desk.world.orders.values() if o["customer"] == desk.customer}
        already = sum(p["amount"] for p in desk.payments.by_key.values() if p["order_id"] in mine)
        if already + quote.amount <= cap:
            return None
        lines = [*quote.lines, f"already refunded to this customer: ${already:.2f}; with this refund: ${already + quote.amount:.2f} (cap ${cap:.2f})"]
        return ApprovalRequest(tc.id, desk.customer, order_id, skus, str(tc.args.get("reason", "")), quote.amount, lines)

    return gate


if __name__ == "__main__":
    shop = new_shop()
    agent = HelplineAgent(s.scripted(s.two_returns), **shop, gate=capped_gate(150.00))
    state = agent.start("run-omar", s.OMAR, s.OMAR_MESSAGE)
    print(f"status: {state.status}; refunds so far: {[(r['order_id'], r['amount']) for r in shop['world'].refunds]}\n")
    print(render_request(state.pending, shop["memory"].render(s.OMAR)))
    state = agent.resume("run-omar", Decision("approve", by="priya@helpline.example"))
    print(f"\nstatus: {state.status}; refunds: {[(r['order_id'], r['amount']) for r in shop['world'].refunds]}")
