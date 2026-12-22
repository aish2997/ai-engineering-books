"""The calibrated judges as evalkit scorers in an ordinary Helpline eval.

    python -m ch06.run_helpline
"""

from __future__ import annotations

from pathlib import Path

from common import ScriptedModel, get_model
from evalkit import Case, Score, load_cases, print_report, run_eval

from .agreement import EXAMPLE_REASONS
from .judge import NAIVE, TONE, Usage, make_judge_scorer, v3_with_examples

DATA = Path(__file__).parent / "data"

# The book's example prices in dollars per million tokens. Use your provider's real ones.
PRICE_IN, PRICE_OUT = 3.00, 15.00

labelled = load_cases(DATA / "labelled_answers.jsonl")

# The "Helpline" under test replays the 60 recorded answers, keyed by ticket id.
helpline_model = get_model(ScriptedModel([(f"Ticket {c.id}\n", c.input["answer"]) for c in labelled], name="helpline-recorded"))


def helpline(ticket: dict) -> str:
    return helpline_model.complete(f"Ticket {ticket['id']}\nCustomer: {ticket['question']}").text


def max_60_words(case: Case, output: str) -> Score:
    """A code scorer alongside the judges: cheap checks stay in code."""
    n = len(output.split())
    return Score("max_60_words", float(n <= 60), f"{n} words")


def cost(usage: Usage) -> float:
    return (usage.input_tokens * PRICE_IN + usage.output_tokens * PRICE_OUT) / 1_000_000


if __name__ == "__main__":
    cases = [Case(c.id, {"id": c.id, "question": c.input["question"], "policy": c.input["policy"]}, tags=[c.tags[0]]) for c in labelled]
    examples = [(c, EXAMPLE_REASONS[c.id]) for c in labelled if c.id in EXAMPLE_REASONS]

    usage = {"naive": Usage(), "correct": Usage(), "tone": Usage()}
    scorers = [
        max_60_words,
        make_judge_scorer("naive_judge", NAIVE, usage["naive"]),
        make_judge_scorer("correct", v3_with_examples(examples), usage["correct"]),
        make_judge_scorer("tone", TONE, usage["tone"]),
    ]
    run = run_eval("helpline-judged", helpline, cases, scorers)
    print_report(run, by_tag=True)

    human = sum(c.expected["correct"] for c in labelled) / len(labelled)
    print(f"\nShare of answers that are correct")
    print(f"  human labels      {human:.0%}")
    print(f"  naive judge       {run.mean('naive_judge'):.0%}")
    print(f"  calibrated judge  {run.mean('correct'):.0%}")

    print("\nOne failure with the judge's reason")
    r = run.failures("correct")[0]
    print(f"  {r.case.id}: {r.output}\n  -> {r.score('correct').reason}")

    print("\nJudge cost for this run (scripted token counts, example prices)")
    for name, u in usage.items():
        print(f"  {name:<8} {u.calls} calls  {u.input_tokens:>6} input tokens  {u.output_tokens:>5} output tokens  ${cost(u):.4f}")
