"""Tests for the approval gate. Run from the code/ folder:  python -m pytest ch12 -q

The tests check what happened to the shop's money, not what the agent said.
"""

from datetime import datetime, timedelta

import pytest

from . import store
from .agent import TASKS, helpline_model
from .gate import PER_CALL, PER_ORDER
from .loop import Decision, decide, start

NOW = datetime(2026, 11, 2, 9, 14)


@pytest.fixture(autouse=True)
def fresh_var(tmp_path, monkeypatch):
    monkeypatch.setattr(store, "VAR", tmp_path)


def paid() -> float:
    return sum(r["amount"] for r in store.load_world().refunds)


def test_refund_over_limit_waits_and_pays_nothing():
    state = start(TASKS["monitor"], helpline_model(), store.load_world(), PER_ORDER, NOW)
    assert state.status == "waiting"
    assert state.request["action"]["args"]["amount"] == 329.00
    assert paid() == 0


def test_state_survives_a_reload_and_approval_pays_once():
    start(TASKS["monitor"], helpline_model(), store.load_world(), PER_ORDER, NOW)
    state = decide("run-0001", Decision("approve", by="dana"), helpline_model(), PER_ORDER, NOW + timedelta(hours=2))
    assert state.status == "done" and paid() == 329.00
    with pytest.raises(ValueError):  # a second decision on the same request is refused
        decide("run-0001", Decision("approve", by="dana"), helpline_model(), PER_ORDER, NOW)
    assert paid() == 329.00


def test_split_refund_gets_past_the_per_call_gate():
    start(TASKS["split"], helpline_model(), store.load_world(), PER_CALL, NOW)
    assert paid() == 329.00


def test_split_refund_is_caught_by_the_per_order_gate():
    state = start(TASKS["split"], helpline_model(), store.load_world(), PER_ORDER, NOW)
    assert state.status == "waiting" and paid() == 164.50


def test_edit_changes_what_runs_and_the_agent_reports_the_edited_amount():
    start(TASKS["headphones"], helpline_model(), store.load_world(), PER_ORDER, NOW)
    state = decide("run-0001", Decision("edit", by="dana", note="fee applies", changes={"amount": 152.15}),
                   helpline_model(), PER_ORDER, NOW)
    assert paid() == 152.15 and "$152.15" in state.final


def test_reject_reaches_the_model_and_it_changes_course():
    start(TASKS["tablet"], helpline_model(), store.load_world(), PER_ORDER, NOW)
    state = decide("run-0001", Decision("reject", by="dana", note="Not shipped. Cancel it instead."),
                   helpline_model(), PER_ORDER, NOW)
    assert paid() == 0 and store.load_world().orders["A-1009"]["status"] == "cancelled"
    assert state.status == "done"


def test_timeout_denies_and_hands_off():
    start(TASKS["monitor"], helpline_model(), store.load_world(), PER_ORDER, NOW)
    state = decide("run-0001", Decision("timeout"), helpline_model(), PER_ORDER, NOW + timedelta(hours=25))
    assert state.status == "handed_off" and paid() == 0
    assert [e["order_id"] for e in store.load_world().escalations] == ["A-1007"]


def test_every_tool_call_has_exactly_one_result_after_any_decision():
    for action in ("approve", "reject", "timeout"):
        store.VAR = store.VAR / action
        start(TASKS["split"], helpline_model(), store.load_world(), PER_ORDER, NOW)
        state = decide("run-0001", Decision(action, note="no"), helpline_model(), PER_ORDER, NOW)
        asked = [tc.id for m in state.messages for tc in m.get("tool_calls", [])]
        answered = [m["tool_call_id"] for m in state.messages if m["role"] == "tool"]
        assert sorted(asked) == sorted(answered)


def test_audit_trail_names_the_person_who_approved():
    start(TASKS["monitor"], helpline_model(), store.load_world(), PER_ORDER, NOW)
    decide("run-0001", Decision("approve", by="dana"), helpline_model(), PER_ORDER, NOW)
    events = store.read_audit("run-0001")
    assert [e["event"] for e in events] == ["message", "tool_executed", "approval_requested", "decision_approve",
                                            "tool_executed", "final_answer"]
    assert events[4]["approved_by"] == "dana"
