"""The Helpline refund agent as a Temporal workflow.

The workflow is the agent loop. It makes no network call and reads no clock:
every model call and every tool call is an activity, so Temporal records its
result and never repeats one that finished.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from datetime import timedelta

from temporalio import activity, workflow
from temporalio.common import RetryPolicy

# The workflow file is re-imported inside Temporal's sandbox on every run.
# These modules have no side effects at import time, so pass them through.
with workflow.unsafe.imports_passed_through():
    from agentkit import ToolError
    from common import assistant
    from worlds.helpline import REFUND_LIMIT, SYSTEM_PROMPT

    from .agent import refund_model
    from .crash import crash_point
    from .journal import from_plain, to_plain
    from .shop import PersistentWorld, Timeout

APPROVAL_WAIT = timedelta(days=3)
shop: PersistentWorld | None = None  # set by the worker process before it starts


@dataclass
class Ticket:
    id: str
    task: str


@dataclass
class ToolRequest:
    name: str
    args: dict
    idempotency_key: str


@activity.defn
async def call_model(messages: list[dict]) -> dict:
    """One model call. Offline this is the scripted model; live it is a network call."""
    reply = refund_model().chat([from_plain(m) for m in messages], system=SYSTEM_PROMPT, tools=[t.spec() for t in shop.tools()])
    return to_plain(assistant(reply))


@activity.defn
async def run_tool(request: ToolRequest) -> dict:
    """One tool call. Returns what the model should read; raises what Temporal should retry."""
    tool = {t.name: t for t in shop.tools()}[request.name]
    args = dict(request.args)
    if request.name == "issue_refund":
        args["idempotency_key"] = request.idempotency_key
    print(f"    activity {request.name}, attempt {activity.info().attempt}", flush=True)
    try:
        result = tool.fn(**args)
    except Timeout:
        raise  # transient: let the retry policy handle it
    except ToolError as exc:
        return {"content": f"error: {exc}", "is_error": True}  # the model's to deal with
    crash_point(f"after_tool:{request.name}")
    return {"content": str(result), "is_error": False}


MODEL_RETRY = RetryPolicy(initial_interval=timedelta(seconds=2), backoff_coefficient=2.0, maximum_attempts=5)
TOOL_RETRY = RetryPolicy(initial_interval=timedelta(seconds=1), backoff_coefficient=2.0, maximum_attempts=4)


@workflow.defn
class RefundAgent:
    def __init__(self) -> None:
        self.decision: str | None = None
        self.waiting_for_approval = False

    @workflow.signal
    def decide(self, decision: str) -> None:
        """A human approver's answer: "approve" or "reject"."""
        self.decision = decision

    @workflow.query
    def is_waiting(self) -> bool:
        return self.waiting_for_approval

    @workflow.run
    async def run(self, ticket: Ticket) -> str:
        messages: list[dict] = [{"role": "user", "content": ticket.task}]
        step = 0
        while True:
            reply = await workflow.execute_activity(
                call_model, messages, start_to_close_timeout=timedelta(seconds=60), retry_policy=MODEL_RETRY
            )
            messages.append(reply)
            if not reply.get("tool_calls"):
                return reply["content"]
            for tc in reply["tool_calls"]:
                step += 1
                if tc["name"] == "issue_refund" and tc["args"]["amount"] > REFUND_LIMIT and not await self.approved():
                    result = {"content": "error: refund over $200 was not approved; escalate to a human", "is_error": True}
                else:
                    request = ToolRequest(tc["name"], tc["args"], idempotency_key=f"{ticket.id}:step-{step}")
                    result = await workflow.execute_activity(
                        run_tool, request, start_to_close_timeout=timedelta(seconds=5), retry_policy=TOOL_RETRY
                    )
                messages.append({"role": "tool", "tool_call_id": tc["id"], "name": tc["name"], **result})

    async def approved(self) -> bool:
        """Wait up to three days for a human's signal. The wait survives restarts."""
        self.waiting_for_approval = True
        try:
            await workflow.wait_condition(lambda: self.decision is not None, timeout=APPROVAL_WAIT)
        except asyncio.TimeoutError:
            return False
        finally:
            self.waiting_for_approval = False
        return self.decision == "approve"
