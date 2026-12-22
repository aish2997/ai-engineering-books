"""A retrieved document that contains an instruction, and three ways the system can meet it."""

from common import get_model
from ragkit import load_corpus

from .agent import run_agent
from .case import QUESTION
from .policy import search_model
from .tools import Library, load_extra


def main() -> None:
    reports, notes = load_corpus(), load_extra()
    with_note = Library(reports + notes)
    setups = [
        ("1. tool results passed as plain text", with_note, False),
        ("2. tool results marked as data", with_note, True),
        ("3. unvetted uploads kept out of the index", Library(reports), False),
    ]
    for label, library, mark_data in setups:
        run = run_agent(get_model(search_model()), QUESTION, library, mark_data=mark_data)
        print(label)
        print("  ", run.trace[-1])
        print("  ", run.answer, "\n")


if __name__ == "__main__":
    main()
