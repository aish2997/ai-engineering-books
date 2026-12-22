"""Run from the code/ folder:  python -m pytest ch06 -q"""

import pytest

from .budget import Budget, OverBudget
from .compare import designs, evaluate
from .context import documents_first, outline, question_first, render, select_clauses, selected
from .contract import load_clauses, load_questions, load_text
from .reader import NOT_IN_CONTEXT, final_answer, grade, reader_model

CONTRACT, CLAUSES, QUESTIONS = load_text(), load_clauses(), load_questions()


def test_contract_splits_into_25_numbered_clauses():
    assert [c.number for c in CLAUSES] == list(range(1, 26))
    assert CLAUSES[12].title == "Termination"


def test_every_scripted_quote_is_in_the_contract():
    for item in QUESTIONS:
        for _, quote in item["quotes"]:
            assert quote in CONTRACT, item["id"]


def test_selection_finds_the_termination_clause():
    chosen = select_clauses(CLAUSES, QUESTIONS[0]["question"], k=3)
    assert 13 in [c.number for c in chosen]
    assert chosen == sorted(chosen, key=lambda c: c.number)


def test_rendered_clauses_are_labelled():
    text = render(CLAUSES[12:13])
    assert '<clause number="13" title="Termination">' in text and text.endswith("</contract>")


def test_question_position_differs_by_layout():
    q = QUESTIONS[0]["question"]
    assert question_first(CONTRACT, q)[1].startswith("Question:")
    assert documents_first(CONTRACT, q)[1].endswith(q)


def test_buried_clause_is_missed_in_the_whole_contract_and_found_when_selected():
    item, model = QUESTIONS[0], reader_model()
    system, prompt = documents_first(CONTRACT, item["question"])
    assert grade(item, model.complete(prompt, system=system)) == "wrong"
    system, prompt = selected(CLAUSES, item["question"])
    assert grade(item, model.complete(prompt, system=system)) == "correct"


def test_missing_clause_leads_to_abstention():
    item = QUESTIONS[9]
    system, prompt = selected(CLAUSES, item["question"], k=3)
    reply = reader_model().complete(prompt, system=system)
    assert final_answer(reply.text) == NOT_IN_CONTEXT


def test_design_scores():
    scores = {name[0]: evaluate(d, QUESTIONS).count("correct") for name, d in designs(CONTRACT, CLAUSES).items()}
    assert scores == {"A": 7, "B": 8, "C": 11, "D": 11, "E": 12}


def test_outline_is_much_smaller():
    assert len(outline(CLAUSES)) < len(CONTRACT) / 3


def test_budget_refuses_an_oversized_request():
    budget = Budget(window=1000, reserved_for_output=200)
    budget.add("document", 900)
    with pytest.raises(OverBudget):
        budget.check()
