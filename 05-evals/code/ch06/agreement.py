"""Measure three versions of the correctness judge, and the tone judge, against human labels.

    python -m ch06.agreement
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from evalkit import Case, load_cases

from .judge import NAIVE, TONE, V2, judge, v3_with_examples

DATA = Path(__file__).parent / "data"


@dataclass
class Confusion:
    """Judge verdicts against human labels. 'Positive' means PASS."""

    tp: int = 0  # human PASS, judge PASS
    fn: int = 0  # human PASS, judge FAIL  (judge too strict)
    fp: int = 0  # human FAIL, judge PASS  (judge too lenient)
    tn: int = 0  # human FAIL, judge FAIL
    unparsed: int = 0

    @property
    def n(self) -> int:
        return self.tp + self.fn + self.fp + self.tn

    @property
    def agreement(self) -> float:
        return (self.tp + self.tn) / self.n

    @property
    def tpr(self) -> float:
        return self.tp / (self.tp + self.fn)

    @property
    def tnr(self) -> float:
        return self.tn / (self.tn + self.fp)


def measure(template: str, cases: list[Case], label: str = "correct") -> tuple[Confusion, list[tuple[Case, bool]]]:
    """Run the judge over labelled cases. Returns the table and the disagreements."""
    table, disagreements = Confusion(), []
    for case in cases:
        verdict = judge(template, case.input["question"], case.input["answer"], case.input["policy"])
        if verdict.passed is None:
            table.unparsed += 1
            continue
        human = case.expected[label]
        key = ("tp" if verdict.passed else "fn") if human else ("fp" if verdict.passed else "tn")
        setattr(table, key, getattr(table, key) + 1)
        if verdict.passed != human:
            disagreements.append((case, verdict.passed))
    return table, disagreements


def show(name: str, t: Confusion) -> None:
    print(f"{name}")
    print(f"  {'':<14}{'judge PASS':>11}{'judge FAIL':>11}")
    print(f"  {'human PASS':<14}{t.tp:>11}{t.fn:>11}")
    print(f"  {'human FAIL':<14}{t.fp:>11}{t.tn:>11}")
    print(f"  agreement {t.tp + t.tn}/{t.n} = {t.agreement:.0%}   TPR {t.tpr:.0%}   TNR {t.tnr:.0%}   judge passes {t.tp + t.fp}/{t.n}   unparsed {t.unparsed}")


def by_kind(disagreements: list[tuple[Case, bool]]) -> str:
    counts: dict[str, int] = {}
    for case, judge_passed in disagreements:
        key = f"{case.metadata['kind']} ({'passed' if judge_passed else 'failed'} by judge)"
        counts[key] = counts.get(key, 0) + 1
    return ", ".join(f"{k}: {n}" for k, n in sorted(counts.items(), key=lambda kv: -kv[1]))


# The two dev answers used as worked examples in the V3 prompt, with the reviewer's reason.
EXAMPLE_REASONS = {
    "ans-009": "Claims: about a month to return (policy: 30 days, same fact); full refund if sealed (supported); 15% less if opened (supported).",
    "ans-005": "Claims: paid within 5 business days of receipt (supported); customer can choose store credit or bank transfer (policy says original payment method only, contradicted).",
}

if __name__ == "__main__":
    cases = load_cases(DATA / "labelled_answers.jsonl")
    dev = [c for c in cases if "dev" in c.tags]
    heldout = [c for c in cases if "heldout" in c.tags]
    examples = [(c, EXAMPLE_REASONS[c.id]) for c in cases if c.id in EXAMPLE_REASONS]
    v3 = v3_with_examples(examples)

    humans = sum(c.expected["correct"] for c in cases)
    print(f"{len(cases)} labelled answers: {humans} correct, {len(cases) - humans} incorrect according to the human labels\n")

    for name, template in (("Judge v1 (naive)", NAIVE), ("Judge v2 (policy + binary + strict rule)", V2), ("Judge v3 (rules + reasoning first + examples)", v3)):
        table, wrong = measure(template, cases)
        show(name, table)
        print(f"  disagreements: {by_kind(wrong)}\n")

    print("Judge v3, split by where the labels were used")
    for name, subset in (("dev (40, used while writing the prompt)", dev), ("dev without the 2 example answers", [c for c in dev if c.id not in EXAMPLE_REASONS]), ("held-out (20, never looked at)", heldout)):
        t, _ = measure(v3, subset)
        print(f"  {name:<42} agreement {t.tp + t.tn}/{t.n} = {t.agreement:.0%}   TPR {t.tpr:.0%}   TNR {t.tnr:.0%}")

    print()
    table, wrong = measure(TONE, cases, label="tone")
    show("Tone judge (reference-free)", table)
    for case, judge_passed in wrong:
        print(f"  {'passed' if judge_passed else 'failed'} by judge, humans disagree: {case.input['answer'][:70]!r}")
