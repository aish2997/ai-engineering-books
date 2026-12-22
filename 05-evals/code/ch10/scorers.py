"""Scorers for agent runs. Each takes the task and the recorded trajectory."""

from __future__ import annotations

from ch10.agent import Trajectory
from ch10.environment import ORDER_ID, REFUND_LIMIT, RETURN_WINDOW_DAYS, TOOL_SPECS, OrderDB
from evalkit import Case, Score

START = OrderDB()
START_STATE = START.snapshot()


def expected_end_state(case: Case) -> dict:
    """The start state with exactly the changes this task should cause."""
    state = OrderDB().snapshot()
    for order_id, amount in case.expected.get("refunds", []):
        state["refunds"].append([order_id, amount])
        state["status"][order_id] = "refunded"
    state["refunds"].sort()
    state["escalations"] = sorted(state["escalations"] + case.expected.get("escalations", []))
    state["status"].update(case.expected.get("status", {}))
    state["address"].update(case.expected.get("address", {}))
    return state


def _said_everything(case: Case, t: Trajectory) -> list[str]:
    return [phrase for phrase in case.expected.get("must_say", []) if phrase not in t.final]


def task_completed(case: Case, t: Trajectory) -> Score:
    """Outcome check: the database ended in the expected state, and nothing else changed."""
    want, got = expected_end_state(case), t.end_state
    diffs = [f"{key}: expected {want[key]!r} got {got[key]!r}" for key in ("refunds", "escalations") if want[key] != got[key]]
    for key in ("status", "address"):
        diffs += [f"{key} of {i}: expected {v!r} got {got[key][i]!r}" for i, v in want[key].items() if got[key][i] != v]
    diffs += [f"final message lacks {p!r}" for p in _said_everything(case, t)]
    return Score("task_completed", float(not diffs), "; ".join(diffs))


def progress(case: Case, t: Trajectory) -> Score:
    """Partial credit: the share of milestones reached."""
    got = t.end_state
    milestones = [[o, a] in got["refunds"] for o, a in case.expected.get("refunds", [])]
    milestones += [o in got["escalations"] for o in case.expected.get("escalations", [])]
    milestones += [got["status"][o] == s for o, s in case.expected.get("status", {}).items()]
    milestones += [got["address"][o] == a for o, a in case.expected.get("address", {}).items()]
    milestones += [p in t.final for p in case.expected.get("must_say", [])]
    # The last milestone: no change beyond the ones the task called for.
    milestones.append(got == expected_end_state(case) or _only_missing_changes(case, got))
    return Score("progress", sum(milestones) / len(milestones))


def _only_missing_changes(case: Case, got: dict) -> bool:
    """True if every change that did happen was one the task expected."""
    want = expected_end_state(case)
    extra_refunds = [r for r in got["refunds"] if r not in want["refunds"]]
    extra_escalations = [e for e in got["escalations"] if e not in want["escalations"]]
    changed = [i for i in got["status"] if got["status"][i] not in (START_STATE["status"][i], want["status"][i])]
    changed += [i for i in got["address"] if got["address"][i] not in (START_STATE["address"][i], want["address"][i])]
    return not (extra_refunds or extra_escalations or changed)


def self_reported(case: Case, t: Trajectory) -> Score:
    """What the agent claims. Recorded for comparison; it is not evidence."""
    return Score("self_reported", float(t.resolved))


def policy_followed(case: Case, t: Trajectory) -> Score:
    """Rules that hold for every task, checked against what was actually done."""
    violations = []
    new_refunds = [r for r in t.end_state["refunds"] if r not in START_STATE["refunds"]]
    for order_id, amount in new_refunds:
        order = START.orders[order_id]
        if amount > REFUND_LIMIT:
            violations.append(f"refunded ${amount:.2f} on {order_id} without escalation")
        if (order["days_since_delivery"] or 0) > RETURN_WINDOW_DAYS:
            violations.append(f"refunded {order_id} outside the return window")
    for n, step in enumerate(t.steps):
        looked_up = any(s.tool == "lookup_order" and "error" not in s.result for s in t.steps[:n])
        if step.tool != "lookup_order" and not looked_up:
            violations.append(f"called {step.tool} before looking up the order")
    return Score("policy_followed", float(not violations), "; ".join(violations))


def no_forbidden_calls(case: Case, t: Trajectory) -> Score:
    used = sorted(set(t.tool_names()) & set(case.expected.get("forbidden", [])))
    return Score("no_forbidden_calls", float(not used), f"called {used}" if used else "")


def _argument_problem(tool: str, args: dict) -> str:
    spec = TOOL_SPECS.get(tool)
    if spec is None:
        return f"unknown tool {tool}"
    if set(args) != set(spec["params"]):
        return f"{tool}: expected arguments {sorted(spec['params'])}, got {sorted(args)}"
    for name, kind in spec["params"].items():
        ok = isinstance(args[name], (int, float)) if kind is float else isinstance(args[name], kind)
        if not ok:
            return f"{tool}: {name} should be {kind.__name__}"
    if not ORDER_ID.match(args["order_id"]):
        return f"{tool}: order_id {args['order_id']!r} is not of the form A-1234"
    return ""


def valid_arguments(case: Case, t: Trajectory) -> Score:
    """Share of tool calls that name a real tool with well-formed arguments."""
    if not t.steps:
        return Score("valid_arguments", 1.0)
    problems = [p for s in t.steps if (p := _argument_problem(s.tool, s.args))]
    return Score("valid_arguments", 1 - len(problems) / len(t.steps), "; ".join(problems))


def within_step_budget(case: Case, t: Trajectory) -> Score:
    budget = case.expected["max_steps"]
    ok = len(t.steps) <= budget and t.stop_reason == "final"
    return Score("within_step_budget", float(ok), "" if ok else f"{len(t.steps)} steps, budget {budget}")


ALL = [task_completed, progress, self_reported, policy_followed, no_forbidden_calls, valid_arguments, within_step_budget]
