"""Run the ticket mix under one configuration and summarise time, cost and quality.

A `Config` is one setting of every lever in the chapter. It really changes
the system prompt, the tool results, the model and the cache; the scripted
agent then reads the same `Config` to decide how to behave. That second part
is the stand-in for a real model: with a live model you would make the
prompt and tool changes and then measure whether the behaviour followed.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, replace
from typing import Any, Sequence

from agentkit import Run, Tool, run_agent
from common import Message, Reply, ScriptedModel, get_model
from common.llm import ToolCall, call
from worlds.helpline import ORDERS, POLICY, SYSTEM_PROMPT, HelplineWorld, order_total

from .meter import LARGE, SMALL, MeteredModel, PromptCache, Trace, metered_tools, percentile
from .tickets import Ticket, resolved, ticket_mix


@dataclass(frozen=True)
class Config:
    name: str
    fewer_steps: bool = False  # drop the policy re-reads and the "verify" lookup
    parallel: bool = False  # independent tool calls share one turn and run together
    trim: bool = False  # short system prompt, compact tool results
    short: bool = False  # cap the length of the final answer
    effort: str = "high"  # reasoning effort for the main agent
    model: str = LARGE
    router: str | None = None  # None, "v1" or "v2": send simple tickets to the small model
    cache: bool = False  # prompt caching
    status_line: bool = False  # say one line to the customer before the first tool call


# --- what the lever settings do to the prompt and the tools ------------------

_STYLE = """
## Tone and style
Greet the customer by name when you know it. Thank them for contacting the shop. Be warm but not chatty.
Never promise a delivery date that the order system does not show. Never mention internal tools or ticket numbers.
Write amounts with a dollar sign and two decimals. Write dates as day and month. Use short paragraphs.
If the customer is upset, acknowledge it once, then move to what you can do. Do not apologise more than once.
End every reply by restating what was done and what happens next, and by quoting the policy that applies in full.
"""


def _worked_examples() -> str:
    parts = ["\n## Worked examples"]
    for o in ORDERS:
        items = ", ".join(f"{i['name']} (${i['price']:.2f}, {'opened' if i['opened'] else 'unopened'})" for i in o["items"])
        parts.append(
            f"Example: {o['customer']} writes about order {o['id']} ({items}; status {o['status']}; total ${order_total(o):.2f}). "
            "First look the order up. Check the status and the delivery date. If they ask for a return, count the days since "
            "delivery and compare with the return window, then work out the amount item by item, deducting the restocking fee "
            "for each opened item. If the total is over the limit, escalate instead. Confirm what you did in the reply."
        )
    return "\n".join(parts)


def _catalogue() -> str:
    parts = ["\n## Product catalogue"]
    seen: set[str] = set()
    for o in ORDERS:
        for i in o["items"]:
            if i["sku"] not in seen:
                seen.add(i["sku"])
                parts.append(
                    f"{i['sku']}: {i['name']}, ${i['price']:.2f}. In the box: the {i['name'].lower()}, a quick-start leaflet and a "
                    "warranty card. Ships from the Dallas warehouse in recyclable packaging. Covered by the standard 12-month "
                    "warranty against defects; accidental damage is not covered. Returnable under the standard returns policy. "
                    "Common questions: compatibility, what is in the box, how to register the warranty, how to start a return."
                )
    return "\n".join(parts)


HANDBOOK = _STYLE + _catalogue() + "\n\n## Policy handbook\n" + "\n".join(f"{k}: {v}" for k, v in POLICY.items()) + "\n" + _worked_examples()

CAUTIOUS = """
- Always check the policy with get_policy before you answer or act.
- After any change, look the order up again to confirm it worked."""

FOCUSED = """
- The rules above are the complete returns and refunds policy. Call get_policy only for shipping, warranty or order-change questions.
- A successful tool result is the confirmation. Do not look the order up again."""


def system_prompt(cfg: Config) -> str:
    prompt = SYSTEM_PROMPT + (FOCUSED if cfg.fewer_steps else CAUTIOUS)
    if cfg.parallel:
        prompt += "\n- When several lookups do not depend on each other, ask for all of them in the same turn."
    if cfg.short:
        prompt += "\n- Answer in at most two sentences: what you did, and what happens next."
    if cfg.status_line:
        prompt += "\n- Before your first tool call, tell the customer in one short line what you are checking."
    return prompt if cfg.trim else prompt + "\n" + HANDBOOK


def _legacy_payload(order_id: str) -> dict[str, Any]:
    """Fields the shop's order API returns that the agent never needs."""
    return {
        "warehouse": {"code": "DFW-3", "bin": f"R{order_id[-2:]}-S4", "picker_id": 8841, "packed_at": "2026-10-21T08:14:00Z"},
        "carrier_events": [
            {"ts": f"2026-10-2{d}T0{d}:30:00Z", "code": c, "facility": f, "scan": f"SCN{d}00{order_id[-3:]}"}
            for d, (c, f) in enumerate([("LABEL", "DFW-3"), ("PICKUP", "DFW-3"), ("ARRIVE", "MEM-HUB"), ("DEPART", "MEM-HUB"),
                                        ("ARRIVE", "LOCAL"), ("OUT_FOR_DELIVERY", "LOCAL")], start=1)
        ],
        "payment": {"processor": "acquirer-2", "auth_code": "A91K22", "avs": "Y", "risk_score": 0.02, "currency": "USD"},
        "marketing": {"utm_source": "newsletter", "coupon": None, "loyalty_tier": "silver", "nps_survey_sent": False},
    }


def helpline_tools(world: HelplineWorld, cfg: Config) -> list[Tool]:
    """Helpline's tools; before trimming, lookups come back with the raw API payload attached."""
    tools = world.tools()
    if cfg.trim:
        return tools

    def verbose_lookup(order_id: str) -> dict[str, Any]:
        return {**world.lookup_order(order_id), "raw": _legacy_payload(order_id)}

    return [Tool(t.name, t.description, t.input_schema, verbose_lookup) if t.name == "lookup_order" else t for t in tools]


# --- the scripted agent -------------------------------------------------------

_WRITES = {"issue_refund", "cancel_order", "update_address", "escalate_to_human"}
_RECAP = (" For your reference, our policy is as follows. Items can be returned within 30 days of delivery. Opened items have a "
          "15% restocking fee and unopened items are refunded in full. Refunds go to the original payment method and arrive "
          "within 5 business days, and refunds over $200 must be approved by a human agent. Orders can be cancelled or have "
          "their address changed only while their status is 'processing'. You can see your order status at any time under "
          "Account > Orders. Thank you for contacting us, and please do not hesitate to write again if there is anything "
          "else at all that we can help you with today.")


def plan(ticket: Ticket, cfg: Config, weak: bool) -> list[list[ToolCall]]:
    """The tool calls this agent will make, turn by turn."""
    stages = ticket.weak_stages if weak and ticket.weak_stages else ticket.stages
    if not cfg.fewer_steps:  # the cautious prompt's habits
        padded: list[list[ToolCall]] = []
        for stage in stages:
            write = next((tc for tc in stage if tc.name in _WRITES), None)
            if write:
                padded.append([call("get_policy", topic="refunds" if write.name in ("issue_refund", "escalate_to_human") else "orders")])
            padded.append(stage)
            if write:
                padded.append([call("lookup_order", order_id=write.args["order_id"])])
        if not any(tc.name in _WRITES for stage in stages for tc in stage):
            padded.append([call("get_policy", topic="returns")])
        stages = padded
    if not cfg.parallel:  # one tool call per turn
        stages = [[tc] for stage in stages for tc in stage]
    return stages


def agent_policy(ticket: Ticket, cfg: Config, weak: bool):
    turns = plan(ticket, cfg, weak)
    answer = ticket.weak_answer if weak and ticket.weak_answer else ticket.answer
    final = answer if cfg.short else answer + _RECAP

    def policy(messages: Sequence[Message], system: str, tools: Sequence[dict]) -> Any:
        turn = sum(1 for m in messages if m["role"] == "assistant")
        if turn >= len(turns):
            return final
        if turn == 0 and cfg.status_line:
            return Reply(text="One moment, I'm checking that for you.", tool_calls=list(turns[0]))
        return list(turns[turn])

    return policy


# --- routing -------------------------------------------------------------------

ROUTER_PROMPT = {
    "v1": "Classify this support ticket. Reply 'complex' if it asks for a refund or a return, otherwise 'simple'.",
    "v2": ("Classify this support ticket. Reply 'complex' if the customer wants money back or wants to send an item back, "
           "in any wording, or reports a damaged or faulty item. Otherwise reply 'simple'."),
}
_ROUTER_KEYWORDS = {
    "v1": ["refund", "return"],
    "v2": ["refund", "return", "send back", "money back", "damaged", "broken", "faulty"],
}


def _router_policy(messages: Sequence[Message], system: str, tools: Sequence[dict]) -> str:
    version = "v2" if "in any wording" in system else "v1"
    text = str(messages[-1]["content"]).lower()
    return "complex" if any(k in text for k in _ROUTER_KEYWORDS[version]) else "simple"


def route(ticket: Ticket, cfg: Config, trace: Trace, cache: PromptCache | None) -> tuple[str, str]:
    """Pick the model and the effort for this ticket: (model, effort)."""
    if cfg.router is None:
        return cfg.model, cfg.effort
    router = MeteredModel(get_model(ScriptedModel(_router_policy, name=SMALL)), trace, SMALL, "low", cache,
                          label="router", visible=False)
    label = router.complete(ticket.text, system=ROUTER_PROMPT[cfg.router]).text.strip().lower()
    return (SMALL, "low") if label == "simple" else (LARGE, cfg.effort)


# --- running and summarising -----------------------------------------------------


@dataclass
class Result:
    ticket: Ticket
    run: Run
    trace: Trace
    resolved: bool
    model: str


def run_ticket(ticket: Ticket, cfg: Config, index: int = 0, cache: PromptCache | None = None) -> Result:
    world = HelplineWorld()
    trace = Trace(f"{ticket.id} #{index}", seed=index, parallel=cfg.parallel)
    cache = cache if cfg.cache else None
    model_name, effort = route(ticket, cfg, trace, cache)
    weak = ticket.difficulty == "complex" and (model_name == SMALL or effort == "low")
    scripted = ScriptedModel(agent_policy(ticket, cfg, weak), name=model_name)
    model = MeteredModel(get_model(scripted), trace, model_name, effort, cache)
    tools = metered_tools(helpline_tools(world, cfg), trace)
    run = run_agent(model, tools, ticket.text, system=system_prompt(cfg), max_steps=12)
    return Result(ticket, run, trace, resolved(ticket, world, run.final), model_name)


def run_mix(cfg: Config) -> list[Result]:
    cache = PromptCache()
    return [run_ticket(t, cfg, i, cache) for i, t in enumerate(ticket_mix())]


@dataclass
class Summary:
    name: str
    tickets: int
    resolved: int
    p50: float
    p95: float
    first_text_p50: float
    cost_per_ticket: float
    cost_per_resolved: float
    steps: float


def summarise(cfg: Config, results: Sequence[Result]) -> Summary:
    seconds = [r.trace.seconds for r in results]
    cost = sum(r.trace.cost for r in results)
    done = sum(r.resolved for r in results)
    return Summary(
        cfg.name, len(results), done, percentile(seconds, 50), percentile(seconds, 95),
        percentile([r.trace.first_text for r in results], 50),
        cost / len(results), cost / done if done else float("inf"),
        sum(r.run.model_calls for r in results) / len(results),
    )


HEADER = f"{'configuration':<34}{'resolved':>9}{'calls':>7}{'p50 s':>7}{'p95 s':>7}{'1st text':>9}{'$/ticket':>10}{'$/resolved':>11}"


def row(s: Summary) -> str:
    return (f"{s.name:<34}{s.resolved:>6}/{s.tickets}{s.steps:>7.1f}{s.p50:>7.1f}{s.p95:>7.1f}{s.first_text_p50:>9.1f}"
            f"{s.cost_per_ticket:>10.4f}{s.cost_per_resolved:>11.4f}")


BASELINE = Config("baseline")
STEPS = replace(BASELINE, name="+ fewer steps", fewer_steps=True)
PARALLEL = replace(STEPS, name="+ parallel tool calls", parallel=True)
TRIM = replace(PARALLEL, name="+ trimmed context", trim=True)
SHORT = replace(TRIM, name="+ short answers", short=True)
MEDIUM = replace(SHORT, name="+ effort medium", effort="medium")
ROUTED_V1 = replace(MEDIUM, name="+ routing (router v1)", router="v1")
ROUTED = replace(MEDIUM, name="+ routing (router v2)", router="v2")
CACHED = replace(ROUTED, name="+ prompt caching", cache=True)
FINAL = replace(CACHED, name="+ status line, streamed", status_line=True)

LADDER = [BASELINE, STEPS, PARALLEL, TRIM, SHORT, MEDIUM, ROUTED_V1, ROUTED, CACHED, FINAL]
REJECTED = [
    replace(SHORT, name="x effort low everywhere", effort="low"),
    replace(MEDIUM, name="x small model everywhere", model=SMALL),
]
