"""Run from code/:  python -m pytest ch07 -q"""

from ragkit import Answer, Chunk, Hit, load_questions
from common import Reply

from .failures import classify
from .pipeline import Result, build, is_correct, supported
from .prompt_versions import prompt_v3
from ragkit import build_prompt


def test_grader_needs_every_part() -> None:
    q = {"answer": "Tessmar Pumpen, for SEK 640 million"}
    assert is_correct(q, "It bought Tessmar Pumpen for SEK 640 million. [x]")
    assert not is_correct(q, "It bought Tessmar Pumpen.")


def test_unanswerable_is_right_only_when_abstaining() -> None:
    q = {"answer": None}
    assert is_correct(q, "I don't know.")
    assert not is_correct(q, "The gross margin was 38.5 percent. [NORD-2025-Q1#costs-and-margins-1]")


def test_supported_rejects_invented_ids_and_text() -> None:
    chunk = Chunk("d#a-1", "d", "T", "A", "The margin was 5 percent.")
    assert supported(Answer("q", "The margin was 5 percent. [d#a-1]", [chunk], Reply()))
    assert not supported(Answer("q", "The margin was 5 percent. [d#zzz]", [chunk], Reply()))
    assert not supported(Answer("q", "The margin was 9 percent. [d#a-1]", [chunk], Reply()))
    assert not supported(Answer("q", "The margin was 5 percent.", [chunk], Reply()))


def test_prompt_matches_shared_kit() -> None:
    chunk = Chunk("d#a-1", "d", "T", "A", "Text.")
    assert prompt_v3("Q?", [chunk]) == build_prompt("Q?", [chunk])


def test_baseline_numbers() -> None:
    pipeline = build("keyword", k=5)
    results = [pipeline.run(q) for q in load_questions()]
    labels = [classify(r, 5) for r in results]
    assert labels.count("correct") == 26
    assert labels.count("unanswerable but answered") == 3
    assert labels.count("retrieved but ranked low") == 12
