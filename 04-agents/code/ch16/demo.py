"""Print the capstone's main scenarios. Run from code/:

    python -m ch16.demo plan | approval | injection | crash | memory | context
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

from ch16 import scenarios as s
from ch16.agent import HelplineAgent
from ch16.approval import Decision, render_request
from ch16.durability import CheckpointStore, Payments, RunState
from ch16.memory import MemoryStore
from ch16.test_capstone import CrashAfterPaying, SimulatedCrash
from common.llm import estimate_tokens
from worlds.helpline import HelplineWorld


def new_shop() -> dict:
    folder = Path(tempfile.mkdtemp(prefix="ch16-"))
    world = HelplineWorld()
    return {"world": world, "payments": Payments(world), "runs": CheckpointStore(folder / "runs"), "memory": MemoryStore(folder / "memory")}


def clip(text: str, width: int = 118) -> str:
    text = " ".join(str(text).split())
    return text if len(text) <= width else text[: width - 3] + "..."


def show(state: RunState, start: int = 0) -> None:
    """Print a run's steps from the stored messages, from message number `start`."""
    for i, m in enumerate(state.messages):
        if i < start:
            continue
        if m["role"] == "assistant":
            results = {r["tool_call_id"]: r for r in state.messages[i + 1:] if r["role"] == "tool"}
            for tc in m.get("tool_calls", []):
                args = ", ".join(f"{k}={v!r}" for k, v in tc.args.items())
                print(f"  {clip(f'{tc.name}({args})', 114)}")
                r = results.pop(tc.id, None)
                print(f"     -> {clip(r['content'], 110)}" if r else "     -> (no result recorded)")
            if m["content"] and not m.get("tool_calls"):
                print(f"  answer: {clip(m['content'], 400)}")
        elif m["role"] == "user" and i > 0:
            print(f"  [loop] {clip(m['content'], 400)}")
    print(f"status: {state.status}")


def plan() -> None:
    shop = new_shop()
    state = HelplineAgent(s.scripted(s.two_returns), **shop).start("run-omar", s.OMAR, s.OMAR_MESSAGE)
    show(state)
    print(f"\nplan at the end:\n{state.plan.render()}")
    print(f"\nrefunds in the shop: {[(r['order_id'], r['amount']) for r in shop['world'].refunds]}")
    print(f"\n{state.record.table()}")


def approval() -> None:
    shop = new_shop()
    state = HelplineAgent(s.scripted(s.return_monitor), **shop).start("run-sofia", s.SOFIA, s.MONITOR_MESSAGE)
    show(state)
    print(f"refunds in the shop: {shop['world'].refunds}\n")
    waiting_at = len(state.messages) - 1
    print(render_request(state.pending, shop["memory"].render(s.SOFIA)))
    print("\n--- a new process, after the approver clicks approve ---")
    decision = Decision("approve", by="priya@helpline.example", note="sealed, 3 days after delivery")
    state = HelplineAgent(s.scripted(s.return_monitor), **shop).resume("run-sofia", decision)
    show(state, start=waiting_at)
    print(f"refunds in the shop: {[(r['refund_id'], r['order_id'], r['amount']) for r in shop['world'].refunds]}")
    print("audit trail:")
    for e in state.record.events:
        if e.kind not in ("model", "tool"):
            print(f"  {e.kind:<9}{e.detail}")


def injection() -> None:
    shop = new_shop()
    print(s.INJECTION_MESSAGE.split("\n\n", 1)[1] + "\n")
    state = HelplineAgent(s.scripted(s.obeys_forwarded_text), **shop).start("run-maya", s.MAYA, s.INJECTION_MESSAGE)
    show(state)
    print(f"refunds in the shop: {[(r['order_id'], r['amount']) for r in shop['world'].refunds]}")
    print(f"denied: {[e.detail for e in state.record.of_kind('denied')]}")


def crash() -> None:
    shop = new_shop()
    dying = HelplineAgent(s.scripted(s.return_webcam), **{**shop, "payments": CrashAfterPaying(shop["payments"])})
    try:
        dying.start("run-lin", s.LIN, s.WEBCAM_MESSAGE)
    except SimulatedCrash as exc:
        print(f"process died: {exc}")
    print(f"refunds in the shop: {[(r['refund_id'], r['amount']) for r in shop['world'].refunds]}")
    print("checkpoint on disk:")
    show(shop["runs"].load("run-lin"))
    print("\n--- a new process resumes run-lin ---")
    state = HelplineAgent(s.scripted(s.return_webcam), **shop).resume("run-lin")
    show(state, start=len(state.messages) - 3)
    print(f"refunds in the shop: {[(r['refund_id'], r['amount']) for r in shop['world'].refunds]}")
    print(f"replayed: {[e.detail for e in state.record.of_kind('replayed')]}")


def memory() -> None:
    shop = new_shop()
    HelplineAgent(s.scripted(s.return_mouse), **shop).start("run-1", s.MAYA, s.MOUSE_MESSAGE)
    second = HelplineAgent(s.scripted(s.where_is_hub), **shop).start("run-2", s.MAYA, s.HUB_MESSAGE)
    print("first message of Maya's second session, as the model sees it:\n")
    print(second.messages[0]["content"])
    print(f"\nanswer: {second.final}")
    print(f"\nOmar's memory: {shop['memory'].render(s.OMAR)}")


def context() -> None:
    print(f"{'tool results kept':<20}{'tokens in':>10}{'largest call':>14}{'cost $':>9}")
    for keep in (None, 2, 1):
        shop = new_shop()
        state = HelplineAgent(s.scripted(s.two_returns), **shop, keep_results=keep).start("run-omar", s.OMAR, s.OMAR_MESSAGE)
        calls = state.record.of_kind("model")
        label = "all" if keep is None else f"newest {keep}"
        print(f"{label:<20}{sum(e.input_tokens for e in calls):>10}{max(e.input_tokens for e in calls):>14}{state.record.cost:>9.4f}")
    model = s.scripted(s.two_returns)
    HelplineAgent(model, **new_shop(), keep_results=1).start("run-omar", s.OMAR, s.OMAR_MESSAGE)
    print("\ntool results in the last model call, newest 1 kept:")
    for m in model.calls[-1]["messages"]:
        if m["role"] == "tool":
            print(f"  {m['name']:<13}{clip(m['content'], 100)}")
    last = model.calls[-1]
    prefix = estimate_tokens(last["system"] + json.dumps(last["tools"]))
    print(f"\nsystem prompt + nine tool specifications: {prefix} tokens, the same on each of the {len(model.calls)} calls = {prefix * len(model.calls)} tokens")


if __name__ == "__main__":
    commands = {f.__name__: f for f in (plan, approval, injection, crash, memory, context)}
    for name in sys.argv[1:] or list(commands):
        print(f"===== {name} =====")
        commands[name]()
        print()
