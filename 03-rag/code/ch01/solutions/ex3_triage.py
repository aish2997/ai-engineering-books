"""Exercise 3: does this problem need retrieval?

Run from the code/ folder:  python -m ch01.solutions.ex3_triage
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class Problem:
    name: str
    needs_outside_knowledge: bool  # the answer depends on text the model was not trained on
    knowledge_tokens: int  # size of that text
    changes_often: bool
    answer_is_computed: bool = False  # a total, an average, a ranking over many rows
    wants_behaviour: bool = False  # a tone, a format, a skill, not a fact


def advise(p: Problem) -> str:
    if p.wants_behaviour:
        return "no retrieval: write a better prompt first, fine-tune only if that fails"
    if not p.needs_outside_knowledge:
        return "no retrieval: the model alone, or plain code"
    if p.answer_is_computed:
        return "a database query, not text retrieval (chapter 13)"
    if p.knowledge_tokens <= 20_000 and not p.changes_often:
        return "no retrieval: put the whole text in the prompt and cache it"
    return "retrieval"


PROBLEMS = [
    Problem("Answer questions over 5,000 filings", True, 150_000_000, True),
    Problem("Answer questions about one 2-page returns policy", True, 900, False),
    Problem("Rewrite support replies in the company's tone of voice", False, 0, False, wants_behaviour=True),
    Problem("Which company had the highest average margin in 2025?", True, 150_000_000, True, answer_is_computed=True),
    Problem("Translate product descriptions into Swedish", False, 0, False),
    Problem("Answer questions about yesterday's order status", True, 50_000_000, True, answer_is_computed=True),
    Problem("Explain what a clause means, citing the firm's 40,000 contracts", True, 400_000_000, True),
    Problem("Summarise the transcript the user just pasted", False, 0, False),
]


def main() -> None:
    for p in PROBLEMS:
        print(f"{p.name}\n  -> {advise(p)}")


if __name__ == "__main__":
    main()
