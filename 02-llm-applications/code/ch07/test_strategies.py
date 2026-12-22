"""Run from the code/ folder:  python -m pytest ch07 -q"""

import pytest

from ch07.chat import InvalidRequest, SYSTEM, load_chat, run_chat, validate_request
from ch07.strategies import Full, LastMessages, PinnedWindow, TokenWindow, memory_note_window, split_turns, summary_window


@pytest.fixture(scope="module")
def history():
    return run_chat(Full()).history


def test_full_history_answers_every_probe():
    run = run_chat(Full())
    assert [log.passed for log in run.logs if log.probe] == [True, True, True, True]


def test_turns_start_with_a_user_message(history):
    turns = split_turns(history)
    assert len(turns) == 60
    assert all(turn[0]["role"] == "user" for turn in turns)


def test_token_window_never_splits_a_tool_pair(history):
    window = TokenWindow(budget=200)
    for end in range(1, len(history) + 1):
        if history[end - 1]["role"] != "user":
            continue  # requests are only built right after a user message or a tool result
        request = window.build(SYSTEM, history[:end])
        validate_request(request.messages)
        assert request.messages[0]["role"] == "user"
        assert request.system[0] == SYSTEM


def test_message_count_trimming_can_orphan_a_tool_result(history):
    with pytest.raises(InvalidRequest):
        validate_request(LastMessages(21).build(SYSTEM, history[:27]).messages)


def test_window_forgets_and_pins_remember():
    assert run_chat(TokenWindow()).probe(25) == "FAIL"
    assert run_chat(PinnedWindow()).probe(25) == "pass"


def test_summary_loses_the_label_code_and_the_note_keeps_it():
    assert run_chat(summary_window()).probe(58) == "FAIL"
    assert run_chat(memory_note_window()).probe(58) == "pass"


def test_stored_history_is_never_trimmed():
    run = run_chat(TokenWindow())
    assert len(split_turns(run.history)) == 60
