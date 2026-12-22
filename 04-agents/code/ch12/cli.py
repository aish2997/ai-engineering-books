"""Start a run, list what is waiting, decide. Each command is a separate process.

Run from the code/ folder:

    python -m ch12.cli reset
    python -m ch12.cli start monitor --at 09:14
    python -m ch12.cli inbox
    python -m ch12.cli decide run-0001 approve --by dana --at 11:40
    python -m ch12.cli decide run-0002 edit amount=152.15 --by dana --note "..."
    python -m ch12.cli decide run-0003 reject --by dana --note "..."
    python -m ch12.cli sweep --at 2026-11-03T09:30      # expire requests nobody answered
    python -m ch12.cli audit run-0001
    python -m ch12.cli handoff run-0001                 # what a person taking over is given
"""

from __future__ import annotations

import argparse
import shutil
from datetime import datetime

from . import store
from .agent import TASKS, helpline_model
from .gate import PER_ORDER, format_request
from .handoff import build_handoff
from .loop import Decision, decide, holding_message, start
from .store import RunState


def report(state: RunState) -> None:
    print(f"{state.run_id}: {state.status}")
    if state.status == "waiting" and state.request:
        print(f"to customer: {holding_message(state.request)}")
    elif state.final:
        print(f"to customer: {state.final}")
    world = store.load_world()
    print(f"refunds in the shop's records: {[(r['order_id'], r['amount']) for r in world.refunds]}")


def cmd_start(args: argparse.Namespace) -> None:
    world = store.load_world()
    state = start(TASKS[args.task], helpline_model(), world, PER_ORDER, store.parse_time(args.at))
    store.save_world(world)
    report(state)


def cmd_inbox(args: argparse.Namespace) -> None:
    waiting = [s for s in store.all_runs() if s.status == "waiting" and s.request]
    print(f"{len(waiting)} request(s) waiting\n")
    for state in waiting:
        print(format_request(state.request) + "\n")


def _value(text: str) -> object:
    try:
        return float(text)
    except ValueError:
        return text


def cmd_decide(args: argparse.Namespace) -> None:
    changes = {k: _value(v) for k, v in (pair.split("=", 1) for pair in args.changes)}
    decision = Decision(args.action, by=args.by, note=args.note, changes=changes)
    report(decide(args.run_id, decision, helpline_model(), PER_ORDER, store.parse_time(args.at)))


def expired(now: datetime) -> list[RunState]:
    return [s for s in store.all_runs()
            if s.status == "waiting" and s.request and datetime.fromisoformat(s.request["expires_at"]) <= now]


def cmd_sweep(args: argparse.Namespace) -> None:
    now = store.parse_time(args.at)
    late = expired(now)
    print(f"{len(late)} request(s) expired at {now.isoformat(timespec='minutes')}")
    for state in late:
        report(decide(state.run_id, Decision("timeout"), helpline_model(), PER_ORDER, now))


def cmd_audit(args: argparse.Namespace) -> None:
    for e in store.read_audit(args.run_id):
        if "tool" in e:
            call = ", ".join(f"{k}={v!r}" for k, v in e["args"].items() if k != "reason")
            detail = f"{e['tool']}({call})"
            if e["event"] == "refused":
                detail += f"  why: {'; '.join(e['why'])}"
            elif e["event"] == "tool_executed":
                detail += f" -> {'error' if e['is_error'] else 'ok'}" + (f", approved by {e['approved_by']}" if e["approved_by"] else "")
            else:
                detail += f"  why: {'; '.join(e['why'])}"
        else:
            detail = "  ".join(str(e[k]) for k in ("changes", "note", "ticket", "text", "steps_completed") if e.get(k) not in (None, "", {}))
        print(f"{e['at']}  {e['actor']:<8} {e['event']:<18} {detail[:118]}")


def cmd_handoff(args: argparse.Namespace) -> None:
    print(build_handoff(store.load_run(args.run_id), store.load_world()))


def main() -> None:
    parser = argparse.ArgumentParser(prog="ch12.cli")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("reset").set_defaults(fn=lambda a: shutil.rmtree(store.VAR, ignore_errors=True))
    p = sub.add_parser("start"); p.add_argument("task", choices=TASKS); p.add_argument("--at"); p.set_defaults(fn=cmd_start)
    sub.add_parser("inbox").set_defaults(fn=cmd_inbox)
    p = sub.add_parser("decide"); p.add_argument("run_id"); p.add_argument("action", choices=["approve", "edit", "reject"])
    p.add_argument("changes", nargs="*", help="for edit: field=value"); p.add_argument("--by", default="reviewer")
    p.add_argument("--note", default=""); p.add_argument("--at"); p.set_defaults(fn=cmd_decide)
    p = sub.add_parser("sweep"); p.add_argument("--at"); p.set_defaults(fn=cmd_sweep)
    p = sub.add_parser("audit"); p.add_argument("run_id", nargs="?"); p.set_defaults(fn=cmd_audit)
    p = sub.add_parser("handoff"); p.add_argument("run_id"); p.set_defaults(fn=cmd_handoff)
    args = parser.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
