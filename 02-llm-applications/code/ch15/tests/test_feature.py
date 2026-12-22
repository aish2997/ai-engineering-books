"""Extraction, question answering, the reliability layer, the test-set gate and the HTTP service."""

import json

import pytest
from fastapi.testclient import TestClient

from common import Reply, ScriptedModel
from ch15.app import app, get_lexa
from ch15.contract import load_contract
from ch15.evaluate import field_accuracy, run_questions
from ch15.extract import ExtractionError, extract_terms
from ch15.lexa import build
from ch15.qa import ask
from ch15.reliability import ReliableModel, RetryPolicy, Unavailable
from ch15.scripted import TERMS, scripted
from ch15.simulated import (LARGE, AuthError, InvalidRequest, Overloaded, RateLimited,
                            SimClock, SimModel)

MSA = load_contract("msa-harbourline")
NDA = load_contract("nda-kestrel")
GOOD = '<quotes>\n[14.1] "This Agreement is governed by the laws of England and Wales."\n</quotes>\n<answer>\nEnglish law [14.1].\n</answer>'


# --- extraction ---------------------------------------------------------------

def test_repair_loop_fixes_a_quote_that_is_not_word_for_word():
    result = extract_terms(scripted("large"), MSA)
    assert result.attempts == 2 and not result.unverified
    assert "liability_cap" in result.problems[0][0]
    assert str(result.terms.renewal_notice.value) == "90 days"


def test_a_field_that_never_verifies_is_flagged_not_dropped():
    invented = {**TERMS["nda-kestrel"], "liability_cap": {"value": "USD 5m", "quote": "Liability is capped at five million dollars.", "clause": "7.3"}}
    result = extract_terms(ScriptedModel.replay([json.dumps(invented)] * 3), NDA)
    assert result.attempts == 3 and list(result.unverified) == ["liability_cap"]


def test_extraction_fails_loudly_when_the_shape_never_validates():
    with pytest.raises(ExtractionError):
        extract_terms(ScriptedModel.replay(["I cannot help with that."] * 3), NDA)


def test_a_truncated_reply_is_not_parsed():
    cut = Reply(text=json.dumps(TERMS["nda-kestrel"])[:200], stop_reason="max_tokens")
    result = extract_terms(ScriptedModel.replay([cut, json.dumps(TERMS["nda-kestrel"])]), NDA)
    assert result.attempts == 2 and "stopped early" in result.problems[0][0]


# --- question answering ---------------------------------------------------------

def test_answer_carries_verified_citations():
    answer = ask(scripted("large"), MSA, "Which law governs the agreement?")
    assert answer.status == "answered" and answer.citations[0].clause == "14.1"


def test_an_invented_quote_never_reaches_the_user():
    fake = '<quotes>\n[9.1] "The Customer may audit the Supplier once a year."\n</quotes>\n<answer>\nOnce a year [9.1].\n</answer>'
    answer = ask(ScriptedModel.replay([fake, fake]), MSA, "What audit rights does the Customer have?")
    assert answer.status == "abstained" and answer.reason == "unverified" and answer.calls == 2


def test_a_figure_that_is_in_no_quote_fails_verification():
    wrong = GOOD.replace("English law", "English law, for 10 years")
    answer = ask(ScriptedModel.replay([wrong, GOOD]), MSA, "Which law governs the agreement?")
    assert answer.status == "answered" and answer.calls == 2  # the repair call fixed it


def test_abstention_on_selected_clauses_widens_to_the_whole_contract():
    answer = ask(scripted("large"), MSA, "Can the price go up?", mode="selected")
    assert answer.status == "answered" and answer.widened and answer.context == "full"
    still = ask(scripted("large"), MSA, "What audit rights does the Customer have?", mode="selected")
    assert still.status == "abstained" and still.reason == "not_in_contract"


def test_refusal_and_truncation_become_abstentions():
    refused = ask(ScriptedModel.replay([Reply(text="", stop_reason="refusal")]), MSA, "Which law governs the agreement?")
    assert refused.reason == "refused"
    cut = Reply(text=GOOD[:60], stop_reason="max_tokens")
    assert ask(ScriptedModel.replay([cut, cut]), MSA, "Which law governs the agreement?").reason == "unverified"


# --- reliability -----------------------------------------------------------------

def reliable(policy: RetryPolicy = RetryPolicy()):
    clock = SimClock()
    primary, fallback = SimModel(scripted("large"), LARGE, clock), SimModel(scripted("small"), LARGE, clock)
    fallback.name = "fallback"
    return ReliableModel(primary, fallback, clock, policy), primary, fallback, clock


def test_retry_waits_at_least_as_long_as_the_server_asked():
    model, primary, _, clock = reliable()
    primary.fail_next = [RateLimited(retry_after=5.0)]
    assert model.complete("<question>Which law governs the agreement?</question>").model == "lexa-large"
    assert clock.now() >= 5.0


def test_falls_back_after_three_failures_and_opens_the_circuit():
    model, primary, _, clock = reliable()
    primary.fail_next = [Overloaded()] * 3
    assert model.complete("<question>x</question>").model == "fallback"
    calls_before = len(primary.inner.calls)
    assert model.complete("<question>x</question>").model == "fallback"  # circuit open: primary not tried
    assert len(primary.inner.calls) == calls_before
    clock.sleep(61)
    assert model.complete("<question>x</question>").model == "lexa-large"  # cooled down


def test_non_retryable_errors_are_not_retried():
    model, primary, _, _ = reliable()
    primary.fail_next = [AuthError("bad key")]
    assert model.complete("<question>x</question>").model == "fallback"
    assert sum("lexa-large attempt" in line for line in model.log) == 1
    primary.fail_next = [InvalidRequest("bad request")]
    with pytest.raises(InvalidRequest):
        model.complete("<question>x</question>")


def test_deadline_stops_retries_and_everything_down_is_unavailable():
    model, primary, fallback, clock = reliable()
    primary.fail_next, fallback.fail_next = ["hang"], [Overloaded()] * 3
    with pytest.raises(Unavailable):
        model.complete("<question>x</question>")
    assert sum("lexa-large attempt" in line for line in model.log) == 1  # a second 15s wait would pass 30s
    assert clock.now() < 30


# --- the test set as a release gate -------------------------------------------------

def test_large_model_meets_the_bar_on_the_question_set():
    clock = SimClock()
    model = SimModel(scripted("large"), LARGE, clock)
    report = run_questions(lambda c, q, ledger: ask(model, c, q, mode="selected", ledger=ledger), clock)
    assert report.count("wrong answer") == 0  # the bar that matters most
    assert report.count("correct") >= 23


def test_large_model_extracts_every_labelled_field():
    right, total, wrong, _ = field_accuracy(scripted("large"))
    assert (right, total, wrong) == (18, 18, [])


# --- the HTTP service -----------------------------------------------------------------

@pytest.fixture
def service():
    lexa, primary, fallback = build()
    app.dependency_overrides[get_lexa] = lambda: lexa
    yield TestClient(app), primary, fallback
    app.dependency_overrides = {}


def events(text: str) -> list[tuple[str, dict]]:
    blocks = [dict(line.split(": ", 1) for line in block.splitlines()) for block in text.strip().split("\n\n")]
    return [(b["event"], json.loads(b["data"])) for b in blocks]


def test_ask_endpoint_returns_a_verified_answer(service):
    client, _, _ = service
    body = client.post("/contracts/msa-harbourline/ask", json={"question": "How long is the initial term?"}).json()
    assert body["status"] == "answered" and body["citations"][0]["clause"] == "3.1" and not body["degraded"]


def test_unknown_contract_and_bad_input(service):
    client, _, _ = service
    assert client.post("/contracts/nope/ask", json={"question": "Anything?"}).status_code == 404
    assert client.post("/contracts/msa-harbourline/ask", json={"question": ""}).status_code == 422


def test_outage_gives_503_and_fallback_is_marked_degraded(service):
    client, primary, fallback = service
    primary.fail_next = [Overloaded()] * 3
    body = client.post("/contracts/msa-harbourline/ask", json={"question": "How long is the initial term?"}).json()
    assert body["degraded"] and body["model"] == "lexa-small"
    fallback.fail_next = [Overloaded()] * 3  # the circuit is open, so only the fallback is tried
    response = client.post("/contracts/msa-harbourline/ask", json={"question": "How long is the initial term?"})
    assert response.status_code == 503 and response.headers["retry-after"] == "30"


def test_stream_sends_citations_before_any_answer_text(service):
    client, _, _ = service
    response = client.post("/contracts/msa-harbourline/ask/stream", json={"question": "Can the price go up?"})
    names = [name for name, _ in events(response.text)]
    assert response.headers["content-type"].startswith("text/event-stream")
    assert names.index("citation") < names.index("token") and names[-1] == "done"
    text = "".join(data["text"] for name, data in events(response.text) if name == "token")
    assert text == events(response.text)[-1][1]["text"]


def test_stream_abstains_without_showing_any_text(service):
    client, _, _ = service
    response = client.post("/contracts/msa-harbourline/ask/stream", json={"question": "What audit rights does the Customer have?"})
    names = [name for name, _ in events(response.text)]
    assert "token" not in names and events(response.text)[-1][1]["status"] == "abstained"


def test_stream_broken_mid_answer_ends_with_an_error_event(service):
    client, primary, _ = service
    primary.drop_stream_after = 20
    response = client.post("/contracts/msa-harbourline/ask/stream", json={"question": "Which law governs the agreement?"})
    names = [name for name, _ in events(response.text)]
    assert names[-1] == "error" and "done" not in names
