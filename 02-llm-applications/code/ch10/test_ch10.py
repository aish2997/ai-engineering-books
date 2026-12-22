"""Run from code/: python -m pytest ch10 -q"""

from collections import Counter

from ch10.before_after import grade, run_all
from ch10.lexa import QUOTE_FIRST, ask_with_quotes, lexa_model, load_questions, verifier_pass
from ch10.verify import load_contract, normalise, split_clauses, unsupported_names, unsupported_numbers, verify_quote

CONTRACT = load_contract()
CLAUSES = split_clauses(CONTRACT)
QUESTIONS = {q.id: q for q in load_questions()}


def test_contract_parses_into_clauses():
    assert len(CLAUSES) == 30
    assert CLAUSES["12.2"] == "This Agreement is governed by the laws of England and Wales."
    assert "5.4" not in CLAUSES


def test_question_set_shape():
    assert len(QUESTIONS) == 15
    assert sum(not q.answerable for q in QUESTIONS.values()) == 5


def test_exact_quote_passes_despite_case_and_spacing():
    assert verify_quote("5.2", "the customer shall pay each   undisputed invoice within forty-five (45) days", CLAUSES).ok
    assert normalise("  The “Fees”  ") == 'the "fees"'


def test_bad_quotes_fail_for_the_right_reason():
    assert verify_quote("5.4", "The Supplier may increase the Fees once per year.", CLAUSES).problem == "clause_not_found"
    assert verify_quote("5.2", "The Customer shall pay invoices within 45 days.", CLAUSES).problem == "quote_not_in_clause"
    assert verify_quote("9.2", "limited to", CLAUSES).problem == "quote_too_short"
    # A real sentence cited under the wrong clause number is also rejected.
    assert verify_quote("5.1", CLAUSES["5.2"], CLAUSES).problem == "quote_not_in_clause"


def test_number_and_name_checks():
    assert unsupported_numbers("Pay within 30 days.", [CLAUSES["5.2"]]) == ["30"]
    assert unsupported_numbers("Pay within 45 days (clause 5.2).", [CLAUSES["5.2"]]) == []
    assert unsupported_numbers("Fees are USD 18,500 a month.", [CLAUSES["5.1"]]) == []
    assert unsupported_names("It is governed by the laws of the State of Delaware.", CONTRACT) == ["State", "Delaware"]


def test_retry_fixes_a_wrong_number_and_a_tidied_quote():
    model = lexa_model()
    for qid in ("Q02", "Q06"):
        outcome = ask_with_quotes(model, CONTRACT, QUESTIONS[qid].question)
        assert outcome.status == "answered" and outcome.calls == 2
        assert all(c.ok for c in outcome.quotes)
        assert grade(QUESTIONS[qid], outcome) == "correct"


def test_invented_clauses_end_as_not_found():
    model = lexa_model()
    for qid in ("Q12", "Q14"):
        outcome = ask_with_quotes(model, CONTRACT, QUESTIONS[qid].question)
        assert outcome.status == "not_found" and outcome.failures


def test_verification_error_is_sent_back_to_the_model():
    model = lexa_model()
    ask_with_quotes(model, CONTRACT, QUESTIONS["Q02"].question)
    retry = model.calls[-1]
    assert retry["system"] == QUOTE_FIRST
    assert "which is in none of the quotes" in retry["messages"][-1]["content"]


def test_verifier_holds_back_the_overclaim():
    model = lexa_model()
    q = QUESTIONS["Q04"]
    outcome = ask_with_quotes(model, CONTRACT, q.question)
    assert outcome.status == "answered"  # the quote is real, so the code checks pass
    assert verifier_pass(model, q.question, outcome).status == "needs_review"


def test_before_and_after_table():
    counts = {name: Counter(g for _, _, g in rows) for name, rows in run_all().items()}
    assert counts["1 naive"]["unsupported"] == 6
    assert counts["2 grounded prompt"]["unsupported"] == 4
    assert counts["3 quotes + code checks"]["unsupported"] == 1
    assert counts["4 ... + verifier call"]["unsupported"] == 0
    assert counts["4 ... + verifier call"]["needs_review"] == 2
    assert counts["3 quotes + code checks"]["abstained_wrongly"] == 1
