"""Too many tools, and loading them on demand.

    python -m ch03.tool_search

Helpline's agent is given the tools of four other teams as well: 47 in all.
We measure what the tool list costs on every model call, then let the agent
start with a `search_tools` tool and load only what it finds.
"""

from __future__ import annotations

import json
import re
from typing import Sequence

from agentkit import Run, Step, Tool, execute, print_run, run_agent
from common import Message, ScriptedModel, assistant, call, estimate_tokens, get_model, tool_result, user
from worlds.helpline import SYSTEM_PROMPT, HelplineWorld

from ch03.tools import HelplineTools

# Tools owned by other teams. Only the specification matters here, so they all share one body.
OTHER_TEAMS: dict[str, list[tuple[str, str]]] = {
    "inventory": [("check_stock", "Units in stock for a SKU, per warehouse."), ("reserve_stock", "WRITES: hold units of a SKU for an order."),
                  ("list_warehouses", "All warehouses with their region codes."), ("get_restock_date", "Expected restock date for a SKU."),
                  ("transfer_stock", "WRITES: move units of a SKU between warehouses."), ("get_sku_details", "Catalogue details for a SKU: name, weight, dimensions."),
                  ("list_low_stock", "SKUs below their reorder threshold."), ("update_reorder_threshold", "WRITES: change the reorder threshold of a SKU."),
                  ("get_supplier", "Supplier contact and lead time for a SKU."), ("create_purchase_order", "WRITES: order more units of a SKU from its supplier.")],
    "marketing": [("create_discount_code", "WRITES: create a discount code with a percentage and an expiry date."), ("get_campaign_stats", "Opens, clicks and orders for an email campaign."),
                  ("list_campaigns", "Email campaigns, newest first."), ("schedule_email", "WRITES: schedule a campaign email to a customer segment."),
                  ("get_segment", "Customers in a marketing segment."), ("unsubscribe_customer", "WRITES: remove a customer from marketing email."),
                  ("get_discount_code", "Details and redemption count of a discount code."), ("list_segments", "All marketing segments with their sizes."),
                  ("create_segment", "WRITES: define a new customer segment from a filter."), ("get_referral_stats", "Referrals and rewards for a customer.")],
    "finance": [("get_invoice", "Invoice PDF link and totals for an order."), ("list_payouts", "Payouts from the payment processor, by date range."),
                ("get_tax_report", "Sales tax collected per state for a period."), ("export_ledger", "Ledger entries for a period as CSV."),
                ("get_chargeback", "Details of a chargeback dispute."), ("respond_to_chargeback", "WRITES: submit evidence for a chargeback dispute."),
                ("get_exchange_rate", "USD to CAD rate for a date."), ("list_failed_payments", "Payments that failed in a period."),
                ("retry_payment", "WRITES: retry a failed payment."), ("get_revenue_summary", "Revenue, refunds and net for a period.")],
    "logistics": [("track_shipment", "Carrier tracking events for an order's shipment."), ("create_return_label", "WRITES: create a prepaid return shipping label for an order."),
                  ("get_shipping_quote", "Shipping price and delivery estimate for an address and weight."), ("list_carriers", "Carriers and the service levels they offer."),
                  ("reroute_shipment", "WRITES: ask the carrier to redirect a shipment that is in transit."), ("report_lost_parcel", "WRITES: open a lost-parcel claim with the carrier."),
                  ("get_delivery_proof", "Proof of delivery (signature or photo) for a shipment."), ("schedule_pickup", "WRITES: book a carrier pickup for a return."),
                  ("get_customs_status", "Customs clearance status for a shipment to Canada."), ("list_delayed_shipments", "Shipments running later than their estimate.")],
}


def other_tools() -> list[Tool]:
    schema = {"type": "object", "properties": {"id": {"type": "string", "description": "The SKU, order id, campaign id or code the request is about."},
                                               "options": {"type": "object", "description": "Filters and settings; see the team's runbook."}}, "required": ["id"]}
    return [Tool(f"{team}_{name}", description, schema, lambda **kwargs: {"ok": True})
            for team, rows in OTHER_TEAMS.items() for name, description in rows]


def spec_tokens(tools: Sequence[Tool]) -> int:
    return estimate_tokens(json.dumps([t.spec() for t in tools]))


def make_search(catalogue: Sequence[Tool], loaded: dict[str, Tool], limit: int = 3) -> Tool:
    """A tool that finds other tools by keyword and loads the best matches."""

    def search_tools(query: str) -> dict:
        words = set(re.findall(r"[a-z]+", query.lower()))
        scored = []
        for t in catalogue:
            text = set(re.findall(r"[a-z]+", f"{t.name} {t.description}".lower()))
            score = len(words & text)
            if score:
                scored.append((score, t.name, t))
        scored.sort(key=lambda row: (-row[0], row[1]))
        found = [t for _, _, t in scored[:limit]]
        for t in found:
            loaded[t.name] = t  # available from the next model call onwards
        return {"loaded": [{"name": t.name, "description": t.description} for t in found],
                "note": "these tools can now be called" if found else "nothing matched; try other words"}

    description = ("Find tools by keyword. Besides the tools you can already see, there are tools for inventory, marketing, "
                   "finance and logistics (shipment tracking, return labels). Search before telling a customer you cannot do something.")
    schema = {"type": "object", "properties": {"query": {"type": "string", "description": "A few words describing what you need to do."}}, "required": ["query"]}
    return Tool("search_tools", description, schema, search_tools)


def run_with_tool_search(model, always: Sequence[Tool], catalogue: Sequence[Tool], task: str, system: str, max_steps: int = 10) -> tuple[Run, list[int]]:
    """The agent loop from chapter 2, except that the tool list can grow between model calls."""
    loaded: dict[str, Tool] = {t.name: t for t in always}
    loaded["search_tools"] = make_search(catalogue, loaded)
    run = Run(task=task, messages=[user(task)])
    tools_per_call: list[int] = []
    while len(run.steps) < max_steps:
        tools_per_call.append(len(loaded))
        reply = model.chat(run.messages, system=system, tools=[t.spec() for t in loaded.values()])
        run.model_calls += 1
        run.input_tokens += reply.input_tokens
        run.output_tokens += reply.output_tokens
        run.messages.append(assistant(reply))
        if not reply.tool_calls:
            run.final = reply.text
            return run, tools_per_call
        for tc in reply.tool_calls:
            result, is_error = execute(loaded, tc)
            run.steps.append(Step(len(run.steps) + 1, tc, result, is_error))
            run.messages.append(tool_result(tc, result, is_error))
    run.stop_reason = "max_steps"
    return run, tools_per_call


TASK = "My order A-1002 was supposed to be here by now. Can you see where the parcel actually is?"


def policy(messages: Sequence[Message], system: str, tools: Sequence[dict]) -> object:
    """Scripted: look the order up, find a tracking tool if none is visible, use it, answer."""
    names = {t["name"] for t in tools}
    done = [m["name"] for m in messages if m["role"] == "tool"]
    if "get_order" not in done:
        return call("get_order", order_id="A-1002")
    if "logistics_track_shipment" not in names:
        return call("search_tools", query="track shipment parcel carrier")
    if "logistics_track_shipment" not in done:
        return call("logistics_track_shipment", id="A-1002")
    return "Order A-1002 has shipped and is with the carrier. I've checked the tracking and it is still in transit; standard shipping takes 3-5 business days."


def main() -> None:
    world = HelplineWorld()
    helpline = HelplineTools(world).tools()
    everything = [*helpline, *other_tools()]
    print(f"Helpline's own tools: {len(helpline):>2} tools, about {spec_tokens(helpline):>5} tokens of specification")
    print(f"with four other teams: {len(everything):>2} tools, about {spec_tokens(everything):>5} tokens, sent on every model call\n")

    run_all = run_agent(get_model(ScriptedModel(policy)), everything, TASK, system=SYSTEM_PROMPT)
    print("All 47 tools loaded up front:")
    print_run(run_all, width=130)

    always = [t for t in helpline if t.name in ("find_orders", "get_order", "get_policy", "escalate_to_human")]
    run_def, per_call = run_with_tool_search(get_model(ScriptedModel(policy)), always, everything, TASK, SYSTEM_PROMPT)
    print("\nFour tools loaded, the rest found by search:")
    print_run(run_def, width=130)
    print(f"tools visible at each model call: {per_call}")
    saved = 1 - run_def.input_tokens / run_all.input_tokens
    print(f"input tokens: {run_all.input_tokens} -> {run_def.input_tokens} ({saved:.0%} fewer), for one extra tool call")


if __name__ == "__main__":
    main()
