"""Contract parsing, the schema, verification, the context builder and the ledger."""

import pytest
from pydantic import ValidationError

from common import Reply
from ch15 import prompts
from ch15.accounting import Ledger, cost
from ch15.context import build_context, select_clauses
from ch15.contract import load_contract
from ch15.schema import ContractTerms, Sourced
from ch15.scripted import KEY, TERMS, scripted
from ch15.simulated import LARGE, SimClock, SimModel
from ch15.verify import numbers, quote_in

MSA = load_contract("msa-harbourline")


def test_contract_is_split_into_clauses():
    assert len(MSA.clauses) == 47
    assert MSA.clause("5.2").heading == "Termination"
    assert MSA.clause("99.9") is None


def test_quote_matching_ignores_case_spacing_and_curly_quotes():
    source = MSA.clause("5.2").text
    assert quote_in("giving 120 days’   WRITTEN notice", source)
    assert not quote_in("giving 90 days' written notice", source)
    assert not quote_in("120 days", source)  # too short to count as evidence


def test_numbers_drop_thousands_separators():
    assert numbers("USD 1,000,000 in any 12-month period, or 1.5%.") == {"1000000", "12", "1.5"}


def test_a_stated_value_needs_evidence_and_not_stated_must_have_none():
    with pytest.raises(ValidationError):
        Sourced[str](value="England", quote=None, clause=None)
    with pytest.raises(ValidationError):
        Sourced[str](value="not stated", quote="some text", clause="1.1")
    assert not Sourced[bool](value="not stated").stated


def test_schema_rejects_a_string_where_an_integer_belongs():
    bad = {**TERMS["msa-harbourline"], "payment_terms": {"value": {"amount": "45 days", "unit": "days"}, "quote": "q", "clause": "4.2"}}
    with pytest.raises(ValidationError):
        ContractTerms.model_validate(bad)


def test_every_scripted_gold_quote_is_really_in_the_contract():
    for entry in KEY.values():
        for clause, text in entry.get("quotes", []):
            contract = MSA if MSA.clause(clause) and quote_in(text, MSA.clause(clause).text) else load_contract("nda-kestrel")
            assert quote_in(text, contract.clause(clause).text)


def test_selection_follows_a_cross_reference():
    question = "Can the Customer give notice of termination for convenience by email?"
    assert "5.2" in [c.id for c in select_clauses(MSA, question)]
    assert "3.2" not in [c.id for c in select_clauses(MSA, question, top_k=1, follow_references=False)]


def test_prefix_is_byte_identical_across_questions():
    a = build_context(MSA, "Can the price go up?", mode="selected")
    b = build_context(MSA, "Which law governs the agreement?", mode="selected")
    assert a.system == b.system and a.selected != b.selected
    assert build_context(MSA, "x", mode="full").system == build_context(MSA).system  # shared with extraction


def test_prompt_templates_are_versioned_and_strict():
    assert prompts.load("qa", "v2").id == "qa@v2"
    assert prompts.load("qa", "v1").sha != prompts.load("qa", "v2").sha
    with pytest.raises(KeyError):
        prompts.load("qa", "v2").render(question="no selected clauses given")


def test_cost_arithmetic():
    assert cost("lexa-large", 1_000_000, 0) == 5.0
    assert cost("lexa-large", 0, 1_000_000) == 25.0
    assert cost("lexa-large", 0, 0, cached_tokens=1_000_000) == 0.5
    assert cost("some-new-model", 1_000_000, 0) == 5.0  # unknown models are costed at the dearest rate


def test_second_call_with_the_same_prefix_reads_the_cache_until_it_expires():
    clock = SimClock()
    model = SimModel(scripted("large"), LARGE, clock)
    context = build_context(MSA, "x", mode="full")
    ask = lambda: model.chat([{"role": "user", "content": "<question>Which law governs the agreement?</question>"}], system=context.system)
    first, second = ask(), ask()
    assert first.cached_tokens == 0 and second.cached_tokens > 1_024
    assert second.input_tokens < first.input_tokens
    clock.sleep(301)
    assert ask().cached_tokens == 0


def test_ledger_totals_by_purpose():
    ledger = Ledger()
    ledger.record(Reply(model="lexa-large", input_tokens=1000, output_tokens=100), "qa", "qa@v2")
    ledger.record(Reply(model="lexa-small", input_tokens=1000, output_tokens=100), "extract", "extract@v1")
    assert ledger.summary()["qa"]["calls"] == 1
    assert ledger.usd == pytest.approx(0.0075 + 0.00075)
