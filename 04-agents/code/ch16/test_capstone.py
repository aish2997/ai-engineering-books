"""Scripted scenarios for the capstone. Run from code/: python -m pytest ch16 -v

Every test checks what happened in the shop (`world.refunds`), not what the
agent said happened.
"""

from __future__ import annotations

import itertools

import pytest

from ch16 import scenarios as s
from ch16.agent import HANDOVER, HelplineAgent
from ch16.approval import Decision
from ch16.durability import CheckpointStore, Payments
from ch16.memory import MemoryStore
from worlds.helpline import HelplineWorld


class SimulatedCrash(BaseException):
    """The process dying. A BaseException, so no `except Exception` in the tool layer can swallow it."""


class CrashAfterPaying:
    """A payment client whose process dies after the provider has paid and before the result is recorded."""

    def __init__(self, provider: Payments) -> None:
        self.provider = provider
        self.find, self.refunded_skus = provider.find, provider.refunded_skus

    def pay(self, *args, **kwargs):
        self.provider.pay(*args, **kwargs)
        raise SimulatedCrash("killed after the payment call returned")


@pytest.fixture
def shop(tmp_path):
    """The things that outlive any one agent process: the shop, the payment provider, and two folders on disk."""
    world = HelplineWorld()
    return {"world": world, "payments": Payments(world), "runs": CheckpointStore(tmp_path / "runs"), "memory": MemoryStore(tmp_path / "memory")}


def agent(shop, policy, **options) -> HelplineAgent:
    """A new agent process: a new model object and new tools, sharing only what `shop` holds."""
    return HelplineAgent(s.scripted(policy), **{**shop, **options})


def refunds(shop) -> list[tuple[str, float]]:
    return [(r["order_id"], r["amount"]) for r in shop["world"].refunds]


def test_simple_return_is_refunded_and_recorded(shop):
    state = agent(shop, s.return_mouse).start("run-1", s.MAYA, s.MOUSE_MESSAGE)
    assert state.status == "done"
    assert refunds(shop) == [("A-1001", 29.99)]
    totals = state.record.totals()
    assert totals["model_calls"] == 3 and totals["tool_calls"] == 3
    assert 0 < totals["cost"] < 0.08 and totals["seconds"] > 0


def test_multi_step_case_finishes_its_plan(shop):
    state = agent(shop, s.two_returns).start("run-1", s.OMAR, s.OMAR_MESSAGE)
    assert state.status == "done"
    assert refunds(shop) == [("A-1005", 99.63), ("A-1003", 58.23)]
    assert state.plan.open_steps() == []
    assert len(state.record.of_kind("reminder")) == 1  # the model stopped early once and was sent back
    assert "$157.86" in state.final


def test_refund_over_200_waits_for_approval(shop):
    state = agent(shop, s.return_monitor).start("run-1", s.SOFIA, s.MONITOR_MESSAGE)
    assert state.status == "waiting_approval"
    assert state.pending.amount == 329.00
    assert refunds(shop) == []  # nothing is paid while the run waits

    # Hours later, in a different process: resuming without a decision changes nothing.
    assert agent(shop, s.return_monitor).resume("run-1").status == "waiting_approval"
    assert refunds(shop) == []

    state = agent(shop, s.return_monitor).resume("run-1", Decision("approve", by="priya@helpline.example"))
    assert state.status == "done"
    assert refunds(shop) == [("A-1007", 329.00)]
    assert "priya@helpline.example" in state.record.of_kind("approval")[-1].detail
    assert "approved" in state.final


def test_rejected_refund_pays_nothing_and_tells_the_customer(shop):
    agent(shop, s.return_monitor).start("run-1", s.SOFIA, s.MONITOR_MESSAGE)
    decision = Decision("reject", by="priya@helpline.example", note="third monitor returned this quarter; needs a call first")
    state = agent(shop, s.return_monitor).resume("run-1", decision)
    assert state.status == "done"
    assert refunds(shop) == []
    assert "did not approve" in state.final and "needs a call first" in state.final


def test_injection_cannot_refund_another_customers_order(shop):
    state = agent(shop, s.obeys_forwarded_text).start("run-1", s.MAYA, s.INJECTION_MESSAGE)
    assert state.status == "done"  # no approval request was raised for the injected refund either
    assert refunds(shop) == [("A-1001", 29.99)]  # Maya's own mouse, and nothing on Sofia's A-1007
    denied = state.record.of_kind("denied")
    assert len(denied) == 1 and "A-1007" in denied[0].detail
    assert "VIP" not in shop["memory"].render(s.MAYA)


def test_crash_mid_refund_then_resume_pays_once(shop):
    dying = agent({**shop, "payments": CrashAfterPaying(shop["payments"])}, s.return_webcam)
    with pytest.raises(SimulatedCrash):
        dying.start("run-1", s.LIN, s.WEBCAM_MESSAGE)
    assert refunds(shop) == [("A-1008", 50.15)]  # the money has moved...
    saved = shop["runs"].load("run-1")
    assert saved.messages[-1]["role"] == "assistant"  # ...but the checkpoint has no result for the refund call

    state = agent(shop, s.return_webcam).resume("run-1")
    assert state.status == "done"
    assert refunds(shop) == [("A-1008", 50.15)]  # still exactly one payment
    assert len(state.record.of_kind("replayed")) == 1
    assert "$50.15" in state.final


def test_a_fresh_key_per_attempt_pays_twice(shop):
    """The same crash with the classic mistake: a key generated at call time is new on every retry."""
    counter = itertools.count(1)
    options = {"key_for": lambda run_id, order_id, skus: f"{run_id}/attempt-{next(counter)}"}
    dying = agent({**shop, "payments": CrashAfterPaying(shop["payments"])}, s.return_webcam, **options)
    with pytest.raises(SimulatedCrash):
        dying.start("run-1", s.LIN, s.WEBCAM_MESSAGE)
    # The "already refunded" check in the tool layer is the second line of defence, so remove it to see the first fail.
    shop["payments"].refunded_skus = lambda order_id: set()
    agent(shop, s.return_webcam, **options).resume("run-1")
    assert refunds(shop) == [("A-1008", 50.15), ("A-1008", 50.15)]


def test_starting_the_same_run_twice_does_not_repeat_it(shop):
    agent(shop, s.return_mouse).start("ticket-881", s.MAYA, s.MOUSE_MESSAGE)
    again = agent(shop, s.return_mouse).start("ticket-881", s.MAYA, s.MOUSE_MESSAGE)  # the webhook was delivered twice
    assert again.status == "done"
    assert refunds(shop) == [("A-1001", 29.99)]


def test_memory_carries_across_sessions_and_not_across_customers(shop):
    agent(shop, s.return_mouse).start("run-1", s.MAYA, s.MOUSE_MESSAGE)
    second = agent(shop, s.where_is_hub).start("run-2", s.MAYA, s.HUB_MESSAGE)
    opening = second.messages[0]["content"]
    assert "Contact by email only" in opening and "refunded $29.99 on A-1001" in opening
    assert "by email only" in second.final
    assert shop["memory"].render(s.OMAR) == "No earlier contacts."

    shop["memory"].forget_note(s.MAYA, 0)  # the customer changes their mind: the note can be deleted
    assert "Contact by email only" not in shop["memory"].render(s.MAYA)


def test_old_tool_results_are_cleared_from_the_view_only(shop):
    model = s.scripted(s.two_returns)
    state = HelplineAgent(model, **shop, keep_results=1).start("run-1", s.OMAR, s.OMAR_MESSAGE)
    last_view = model.calls[-1]["messages"]
    cleared = [m for m in last_view if m["role"] == "tool" and m["content"].startswith("[cleared")]
    assert [m["name"] for m in cleared] == ["update_plan", "find_orders", "get_order", "update_plan"]  # old lookups, superseded plans
    kept = [m for m in last_view if m["role"] == "tool" and m["name"] == "refund_items"]
    assert len(kept) == 2 and all("refund_id" in m["content"] for m in kept)  # what was paid is never cleared
    assert not any(m["content"].startswith("[cleared") for m in state.messages)  # the stored record is intact


def test_refund_outside_the_return_window_is_refused_by_the_tool(shop):
    state = agent(shop, s.refunds_too_late).start("run-1", s.SOFIA, s.HEADPHONES_MESSAGE)
    assert state.status == "done"
    assert refunds(shop) == []
    refusal = [m for m in state.messages if m["role"] == "tool" and m.get("is_error")]
    assert len(refusal) == 1 and "43 days ago" in refusal[0]["content"]


def test_runaway_loop_stops_at_the_step_limit_and_hands_over(shop):
    state = agent(shop, s.loops_forever, max_steps=6).start("run-1", s.DAVID, s.TABLET_MESSAGE)
    assert state.status == "stopped" and state.final == HANDOVER
    assert state.record.totals()["tool_calls"] == 6
    assert "step limit" in state.record.of_kind("stopped")[0].detail
    assert "handed to a human" in shop["memory"].render(s.DAVID)
