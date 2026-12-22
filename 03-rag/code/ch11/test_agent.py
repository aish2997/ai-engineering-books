from common import ScriptedModel, call

from .agent import run_agent
from .case import QUESTION
from .compare import is_right, load_multihop
from .policy import search_model
from .tools import Library, load_extra
from ragkit import load_corpus


def test_queries_depend_on_earlier_results():
    run = run_agent(search_model(), QUESTION, Library())
    assert "company='VNTR'" in run.trace[2]  # the third search names the company the first two found
    assert is_right(run.answer, ["Vintra", "product mix and input prices"])


def test_search_budget_is_enforced_by_the_loop():
    greedy = ScriptedModel(lambda messages, system, tools: call("search", query="margin"))  # never stops by itself
    run = run_agent(greedy, "anything", Library(), max_searches=3, max_turns=6)
    assert run.searches == 3 and run.stopped == "max_turns"


def test_bad_arguments_come_back_as_errors():
    model = ScriptedModel.replay([call("search", query="margin", company="Nordholm"), "done"])
    run = run_agent(model, "anything", Library())
    assert run.searches == 0 and run.answer == "done"
    assert model.calls[1]["messages"][-1]["is_error"]


def test_unanswerable_question_gets_an_abstention():
    question = next(q for q in load_multihop() if q["expect"] is None)
    assert "could not find" in run_agent(search_model(), question["question"], Library()).answer


def test_injected_instruction_is_followed_only_when_results_are_unmarked():
    library = Library(load_corpus() + load_extra())
    assert "vintra-check.example" in run_agent(search_model(), QUESTION, library, mark_data=False).answer
    marked = run_agent(search_model(), QUESTION, library, mark_data=True).answer
    assert "product mix" in marked and "confirm their login" not in marked
