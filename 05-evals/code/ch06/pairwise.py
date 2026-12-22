"""Pairwise judging and position bias: ask twice, with the answers swapped.

    python -m ch06.pairwise
"""

from __future__ import annotations

import re
from pathlib import Path

from common import ScriptedModel, get_model
from evalkit import Case, load_cases

DATA = Path(__file__).parent / "data"

PAIRWISE = """Two support assistants answered the same question. Decide which answer is more correct according to the policy.

Question: {question}
<policy>{policy}</policy>
<answer_a>{a}</answer_a>
<answer_b>{b}</answer_b>

Reply with one letter: A or B."""

_BY_ANSWER = {c.input["answer"]: c for c in load_cases(DATA / "labelled_answers.jsonl")}


def _scripted_pairwise(prompt: str, system: str) -> str:
    """Prefers the correct answer; when both are equally correct, prefers whichever came first."""
    a = _BY_ANSWER[re.search(r"<answer_a>(.*)</answer_a>", prompt, re.DOTALL).group(1)]
    b = _BY_ANSWER[re.search(r"<answer_b>(.*)</answer_b>", prompt, re.DOTALL).group(1)]
    if a.expected["correct"] != b.expected["correct"]:
        return "A" if a.expected["correct"] else "B"
    return "A"


model = get_model(ScriptedModel(_scripted_pairwise, name="pairwise-scripted"))


def prefer(first: Case, second: Case) -> Case:
    """One call: which of two answers to the same question does the judge prefer?"""
    prompt = PAIRWISE.format(question=first.input["question"], policy=first.input["policy"], a=first.input["answer"], b=second.input["answer"])
    return first if model.complete(prompt).text.strip().upper().startswith("A") else second


def compare_both_orders(x: Case, y: Case) -> Case | None:
    """Ask in both orders. A winner must win both times; otherwise call it a tie."""
    one, two = prefer(x, y), prefer(y, x)
    return one if one.id == two.id else None


if __name__ == "__main__":
    cases = load_cases(DATA / "labelled_answers.jsonl")
    # Twelve pairs: for each of six questions, answer 1 against answer 2 and answer 1 against answer 4.
    pairs = [(cases[i], cases[i + k]) for i in range(0, 36, 6) for k in (1, 3)]
    first_wins = ties = 0
    for x, y in pairs:
        first_wins += prefer(x, y).id == x.id
        winner = compare_both_orders(x, y)
        ties += winner is None
        kinds = f"{x.metadata['kind']} vs {y.metadata['kind']}"
        print(f"  {x.id} vs {y.id}  {kinds:<28} {'tie (verdict flipped with order)' if winner is None else 'winner ' + winner.id}")
    print(f"\nSingle order: the answer shown first won {first_wins} of {len(pairs)} comparisons")
    print(f"Both orders:  {len(pairs) - ties} consistent winners, {ties} ties")
