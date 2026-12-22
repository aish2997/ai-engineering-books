"""The agent loop from chapter 2 with two additions: it can stop at a gate, and it can continue later.

`advance` runs the loop until the agent finishes, a gate asks for a person,
or someone stops the run. After every change it saves the run to disk, so
`decide` can pick the run up in another process, minutes or days later.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Callable

from agentkit import execute
from common import ToolCall, assistant, tool_result, user
from common.llm import Model
from worlds.helpline import SYSTEM_PROMPT, HelplineWorld

from . import store
from .gate import Gate, build_request
from .store import RunState


@dataclass
class Decision:
    action: str  # "approve", "edit", "reject" or "timeout"
    by: str = "system"
    note: str = ""
    changes: dict[str, Any] = field(default_factory=dict)  # for "edit": the arguments to replace


def start(task: str, model: Model, world: HelplineWorld, gate: Gate, now: datetime, **kwargs: Any) -> RunState:
    state = RunState(run_id=store.new_run_id(), task=task, messages=[user(task)])
    store.audit(now, state.run_id, "customer", "message", text=task)
    return advance(state, model, world, gate, now, **kwargs)


def _finish_call(state: RunState, world: HelplineWorld, tc: ToolCall, result: str, is_error: bool) -> None:
    """Record one call's result and save. Every call the model made gets exactly one result."""
    state.messages.append(tool_result(tc, result, is_error))
    state.pending.pop(0)
    state.steps += 1
    store.save_world(world)
    store.save_run(state)


def _run_call(state: RunState, world: HelplineWorld, tc: ToolCall, now: datetime, suffix: str = "",
              approved_by: str = "") -> None:
    by_name = {t.name: t for t in world.tools()}
    result, is_error = execute(by_name, tc)
    store.audit(now, state.run_id, "agent", "tool_executed", tool=tc.name, args=tc.args, result=result,
                is_error=is_error, approved_by=approved_by)
    _finish_call(state, world, tc, result + suffix, is_error)


def advance(state: RunState, model: Model, world: HelplineWorld, gate: Gate, now: datetime,
            max_steps: int = 10, on_step: Callable[[RunState], None] | None = None) -> RunState:
    specs = [t.spec() for t in world.tools()]
    state.status = "running"
    while True:
        if store.stop_requested(state.run_id):
            return _stop(state, world, now)
        if not state.pending:
            if state.steps >= max_steps:
                state.status, state.final = "stopped", "(step limit reached)"
                store.save_run(state)
                return state
            reply = model.chat(state.messages, system=SYSTEM_PROMPT, tools=specs)
            state.messages.append(assistant(reply))
            if not reply.tool_calls:
                state.final = reply.text
                state.status = "handed_off" if state.status == "handing_off" else "done"
                store.audit(now, state.run_id, "agent", "final_answer", text=reply.text)
                store.save_run(state)
                return state
            state.pending = list(reply.tool_calls)
            store.save_run(state)
        while state.pending:
            if store.stop_requested(state.run_id):
                return _stop(state, world, now)
            tc = state.pending[0]
            refused = gate.refuse(tc, world)
            if refused:  # code can decide this one: no person is asked
                store.audit(now, state.run_id, "gate", "refused", tool=tc.name, args=tc.args, why=refused)
                _finish_call(state, world, tc, f"error: refused by a policy check: {'; '.join(refused)}", is_error=True)
                continue
            reasons = gate.check(tc, world)
            if reasons:  # the tool is NOT run. Save the question and return.
                state.request = build_request(state.run_id, state.task, tc, reasons, world, now)
                state.status = "waiting"
                store.audit(now, state.run_id, "gate", "approval_requested", request=state.request["request_id"],
                            tool=tc.name, args=tc.args, why=reasons)
                store.save_run(state)
                return state
            _run_call(state, world, tc, now)
            if on_step:
                on_step(state)


def decide(run_id: str, decision: Decision, model: Model, gate: Gate, now: datetime) -> RunState:
    """Apply a person's decision to a waiting run and continue it."""
    state, world = store.load_run(run_id), store.load_world()
    if state.status != "waiting" or state.request is None:
        raise ValueError(f"{run_id} is {state.status}, not waiting for a decision")
    tc, request_id = state.pending[0], state.request["request_id"]
    state.request = None
    store.audit(now, run_id, decision.by, f"decision_{decision.action}", request=request_id,
                note=decision.note, changes=decision.changes)

    if decision.action == "approve":
        _run_call(state, world, tc, now, f"\n(approved by a human reviewer, {decision.by})", approved_by=decision.by)
    elif decision.action == "edit":
        edited = ToolCall(tc.name, {**tc.args, **decision.changes}, tc.id)
        changed = ", ".join(f"{k} {tc.args[k]!r} -> {v!r}" for k, v in decision.changes.items())
        state.pending[0] = edited
        _run_call(state, world, edited, now, (
            f"\n(a human reviewer, {decision.by}, changed this call before it ran: {changed}. "
            f"Reviewer's note: {decision.note} Tell the customer what was actually done.)"), approved_by=decision.by)
    elif decision.action == "reject":
        _finish_call(state, world, tc, (
            f"error: rejected by a human reviewer ({decision.by}). The action was not run. Reason: {decision.note} "
            "Do not retry it, whole or in parts."), is_error=True)
    elif decision.action == "timeout":
        ticket = world.escalate_to_human(tc.args.get("order_id", ""), f"approval {request_id} expired with no decision")
        store.audit(now, run_id, "system", "handed_off", ticket=ticket["ticket"])
        _finish_call(state, world, tc, (
            "error: no reviewer answered in time. The action was not run. The case has been handed to the human "
            f"support queue as {ticket['ticket']}. Tell the customer a person will contact them."), is_error=True)
        state.status = "handing_off"
        return _last_word(state, model, world, now)
    else:
        raise ValueError(f"unknown decision {decision.action!r}")
    return advance(state, model, world, gate, now)


def _last_word(state: RunState, model: Model, world: HelplineWorld, now: datetime) -> RunState:
    """After a hand-off the agent may say one thing to the customer and take no more actions."""
    for tc in list(state.pending):
        _finish_call(state, world, tc, "error: not run, the case was handed to a person", is_error=True)
    reply = model.chat(state.messages, system=SYSTEM_PROMPT, tools=[])
    state.messages.append(assistant(reply))
    state.final, state.status = reply.text, "handed_off"
    store.audit(now, state.run_id, "agent", "final_answer", text=reply.text)
    store.save_run(state)
    return state


def _stop(state: RunState, world: HelplineWorld, now: datetime) -> RunState:
    """An operator pressed stop: cancel what has not run, keep everything that has."""
    for tc in list(state.pending):
        _finish_call(state, world, tc, "error: not run, the run was stopped by an operator", is_error=True)
        state.steps -= 1  # a cancelled call is not a step taken
    state.status, state.request = "stopped", None
    store.audit(now, state.run_id, "operator", "stopped", steps_completed=state.steps)
    store.save_run(state)
    return state


def holding_message(request: dict[str, Any]) -> str:
    """What the customer is told while a person decides. Written by code, so it cannot promise anything."""
    return ("Thanks, I have what I need. This request needs a check by a member of our team before I can "
            f"complete it. You will hear from us by {request['expires_at'].replace('T', ' ')} at the latest.")
