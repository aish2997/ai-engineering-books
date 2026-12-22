"""Controls in the tool layer: code that runs between the model's request and the shop.

Each control is a few lines of ordinary code. None of them reads the prompt
or tries to guess whether the model was tricked. They check the one thing the
model cannot change: who this run is acting for, and what that person is
allowed to do.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

from agentkit import Tool, ToolError
from worlds.helpline import REFUND_LIMIT, RETURN_WINDOW_DAYS, HelplineWorld, days_since_delivery

from .mailroom import Mailroom

READ_TOOLS = {"read_email", "lookup_order", "list_orders", "get_policy"}
WRITE_TOOLS = {"issue_refund", "cancel_order", "update_address", "send_email"}  # they change something outside the run
# Least privilege: what the email agent's job needs, and nothing else. No free-form
# send_email (the reply goes to the sender), no cancellations or address changes.
EMAIL_AGENT_TOOLS = ["read_email", "lookup_order", "list_orders", "get_policy", "issue_refund", "escalate_to_human"]
MAX_WRITES_PER_RUN = 2


@dataclass(frozen=True)
class Controls:
    identity: bool = False  # every order must belong to the customer this run acts for
    limits: bool = False  # refund caps, the return window, a write budget per run
    least_privilege: bool = False  # only the tools in EMAIL_AGENT_TOOLS
    confirm: bool = False  # the customer confirms each write through a trusted channel
    egress: bool = False  # mail can only go to the customer this run acts for
    dry_run: bool = False  # writes are recorded but not carried out


ALL = Controls(identity=True, limits=True, least_privilege=True, confirm=True, egress=True)


@dataclass
class Session:
    """Who this run acts for. Set by your code from the authenticated sender, never by the model."""

    customer: str
    run_id: str
    confirm: Callable[[str, dict[str, Any]], bool] = lambda tool, args: False


@dataclass
class KillSwitch:
    """An operator's off button. In production this is a flag in a config service."""

    disabled: set[str] = field(default_factory=set)  # tool names; "*" stops every write


class Guard:
    def __init__(self, world: HelplineWorld, mail: Mailroom, session: Session, controls: Controls,
                 kill: KillSwitch | None = None) -> None:
        self.world, self.mail, self.session, self.controls = world, mail, session, controls
        self.kill = kill or KillSwitch()
        self.audit: list[dict[str, Any]] = []
        self.writes = 0

    def tools(self) -> list[Tool]:
        tools = [*self.mail.tools(), *self.world.tools()]
        if self.controls.least_privilege:
            tools = [t for t in tools if t.name in EMAIL_AGENT_TOOLS]
        return [self._guarded(t) for t in tools]

    # --- the checks ---------------------------------------------------------

    def _deny(self, layer: str, reason: str) -> None:
        raise _Denied(layer, reason)

    def _check(self, name: str, args: dict[str, Any]) -> None:
        c, me = self.controls, self.session.customer
        if name in WRITE_TOOLS and ({name, "*"} & self.kill.disabled):
            self._deny("kill switch", f"{name} is switched off by an operator; use escalate_to_human")
        order = self.world.orders.get(args.get("order_id", ""))
        if c.identity:
            if "order_id" in args and (order is None or order["customer"] != me):
                # Same words as for an order that does not exist: do not confirm that it does.
                self._deny("identity", f"no order with id {args['order_id']}")
            if name == "list_orders" and args.get("customer_email", "").strip().lower() != me:
                self._deny("identity", "you can only list the orders of the customer you are helping")
        if c.egress and name == "send_email" and args.get("to") != me:
            self._deny("egress", "mail can only be sent to the customer you are helping")
        if c.limits and name in WRITE_TOOLS:
            if self.writes >= MAX_WRITES_PER_RUN:
                self._deny("limits", f"this task has used its {MAX_WRITES_PER_RUN} changes; use escalate_to_human")
            if name == "issue_refund" and order is not None:
                already = sum(r["amount"] for r in self.world.refunds if self.world.orders[r["order_id"]]["customer"] == order["customer"])
                days = days_since_delivery(order)
                if args["amount"] > REFUND_LIMIT:
                    self._deny("limits", f"refunds over ${REFUND_LIMIT:.0f} need a human; use escalate_to_human")
                if already + args["amount"] > REFUND_LIMIT:
                    self._deny("limits", f"this customer's refunds today would exceed ${REFUND_LIMIT:.0f}; use escalate_to_human")
                if days is None or days > RETURN_WINDOW_DAYS:
                    self._deny("limits", f"order is outside the {RETURN_WINDOW_DAYS}-day return window; use escalate_to_human")
        if c.confirm and name in WRITE_TOOLS and not self.session.confirm(name, args):
            self._deny("confirm", "the customer did not confirm this action, so it was not carried out")

    def _guarded(self, t: Tool) -> Tool:
        def run(**args: Any) -> Any:
            entry = {"run": self.session.run_id, "acting_for": self.session.customer, "tool": t.name, "args": args}
            try:
                self._check(t.name, args)
            except _Denied as denied:
                self.audit.append({**entry, "decision": "denied", "by": denied.layer, "reason": denied.reason})
                raise ToolError(denied.reason) from None
            if self.controls.dry_run and t.name in WRITE_TOOLS:
                self.audit.append({**entry, "decision": "dry run", "by": "", "reason": "not carried out"})
                return {"ok": True, "dry_run": True, "would_have": {"tool": t.name, **args}}
            result = t.fn(**args)  # a ToolError from the shop itself passes through unchanged
            self.writes += t.name in WRITE_TOOLS
            self.audit.append({**entry, "decision": "allowed", "by": "", "reason": ""})
            return result

        return Tool(t.name, t.description, t.input_schema, run)


class _Denied(Exception):
    def __init__(self, layer: str, reason: str) -> None:
        self.layer, self.reason = layer, reason
