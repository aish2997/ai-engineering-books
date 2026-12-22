"""Kvartal's offline eval of the two retrieval pipelines, and the same results
re-weighted to the mix of questions seen in production.

Run from the code/ folder:  python -m ch13.offline
"""

from __future__ import annotations

import random
from pathlib import Path

from common import ScriptedModel, get_model
from evalkit import Case, RunResult, Score, load_cases, run_eval, save_cases

from ch13.simulate import COMPANIES, generate, make_question

DATA = Path(__file__).parent / "data"
CASES_FILE = DATA / "offline_cases.jsonl"
PER_TYPE = 100
OFFLINE_QUARTERS = [f"Q{q} {year}" for year in (2024, 2025, 2026) for q in (1, 2, 3, 4)][:11]

# How many of the 100 cases of each type each pipeline gets right offline.
OFFLINE_CORRECT = {
    ("control", "single"): (3, 86), ("treatment", "single"): (3, 86),  # (seed, count): same cases
    ("control", "multi"): (1, 52), ("treatment", "multi"): (2, 64),
}


def build_cases() -> list[Case]:
    """The offline set as the team first built it: half hard multi-document questions."""
    rng = random.Random(5)
    cases: list[Case] = []
    seen: set[str] = set()
    for kind in ("single", "multi"):
        while sum(kind in c.tags for c in cases) < PER_TYPE:
            question, _, answer = make_question(rng, kind, rng.choice(COMPANIES), OFFLINE_QUARTERS)
            if question not in seen:  # no duplicate questions
                seen.add(question)
                cases.append(Case(id=f"{kind}-{len(cases) % PER_TYPE:03d}", input=question, expected=answer, tags=[kind]))
    return cases


def scripted_pipeline(variant: str, cases: list[Case]) -> ScriptedModel:
    """Stand-in for a whole RAG pipeline: right on a fixed subset of cases, wrong on the rest."""
    answers = {}
    for kind in ("single", "multi"):
        seed, count = OFFLINE_CORRECT[(variant, kind)]
        right = set(random.Random(seed).sample(range(PER_TYPE), count))
        for i, case in enumerate(c for c in cases if kind in c.tags):
            answers[case.input] = case.expected if i in right else "I could not find that in the filings."
    return ScriptedModel(lambda prompt, system: answers[prompt], name=f"kvartal-{variant}")


def correct(case: Case, output: str) -> Score:
    return Score("correct", 1.0 if output == case.expected else 0.0)


def run_offline(variant: str, cases: list[Case]) -> RunResult:
    pipeline = get_model(scripted_pipeline(variant, cases))
    return run_eval(f"offline-{variant}", lambda q: pipeline.complete(q).text, cases, [correct])


def reweighted(run: RunResult, weights: dict[str, float]) -> float:
    """Mean score if each slice counted in proportion to `weights` instead of its size in the dataset."""
    return sum(share * run.mean("correct", tag) for tag, share in weights.items())


def main() -> None:
    if not CASES_FILE.exists():
        save_cases(build_cases(), CASES_FILE)
    cases = load_cases(CASES_FILE)
    runs = {v: run_offline(v, cases) for v in ("control", "treatment")}

    dataset_mix = {k: sum(k in c.tags for c in cases) / len(cases) for k in ("single", "multi")}
    log = generate()
    production_mix = {k: sum(t["question_type"] == k for t in log) / len(log) for k in ("single", "multi")}

    print(f"{'':<26}{'control':>9}{'treatment':>11}{'change':>10}")
    for kind in ("single", "multi"):
        c, t = runs["control"].mean("correct", kind), runs["treatment"].mean("correct", kind)
        print(f"{kind + '-document':<26}{c:>9.2f}{t:>11.2f}{(t - c) * 100:>+8.1f} pt")
    for label, mix in (("dataset mix", dataset_mix), ("production mix", production_mix)):
        c, t = reweighted(runs["control"], mix), reweighted(runs["treatment"], mix)
        name = f"{label} ({mix['multi']:.0%} multi)"
        print(f"{name:<26}{c:>9.3f}{t:>11.3f}{(t - c) * 100:>+8.1f} pt")


if __name__ == "__main__":
    main()
