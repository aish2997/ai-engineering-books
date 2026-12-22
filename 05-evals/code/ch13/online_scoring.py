"""Online scoring: sample logged traces and score them with evalkit scorers.

There is no reference answer in production, so every scorer here is
reference-free: it looks only at the question, the retrieved context and the
answer that was actually sent.

Run from the code/ folder:  python -m ch13.online_scoring
"""

from __future__ import annotations

import re

from common import ScriptedModel, get_model
from evalkit import Case, RunResult, Score, run_eval

from ch13.assign import sampled
from ch13.simulate import generate

SAMPLE_RATE = 0.10
SCORERS = ["has_citation", "numbers_grounded", "answers_question"]


def has_citation(case: Case, answer: str) -> Score:
    ok = bool(re.search(r"\[\d+\]", answer))
    return Score("has_citation", 1.0 if ok else 0.0, "" if ok else "no [n] citation")


def numbers_grounded(case: Case, answer: str) -> Score:
    """Every figure in the answer must appear in the question or the retrieved context."""
    allowed = set(re.findall(r"\d+", case.input["question"] + " " + " ".join(case.input["context"])))
    figures = set(re.findall(r"\d+", re.sub(r"\[\d+\]", "", answer)))
    invented = sorted(figures - allowed)
    return Score("numbers_grounded", 0.0 if invented else 1.0, f"not in context: {invented}" if invented else "")


JUDGE_SYSTEM = (
    "You are checking an answer from a financial question-answering system. Does the answer "
    "give the information the question asks for? A reply that says the information could not "
    "be found does not. Reply YES or NO, then one short reason."
)


def _scripted_judge(prompt: str, system: str) -> str:
    """Offline stand-in for the judge. It recognises the system's non-answers."""
    answer = prompt.rsplit("Answer:", 1)[-1].lower()
    if "could not find" in answer or not answer.strip():
        return "NO - the answer does not provide the requested figure"
    return "YES - the answer gives the requested figure"


judge = get_model(ScriptedModel(_scripted_judge, name="scripted-judge"))


def answers_question(case: Case, answer: str) -> Score:
    reply = judge.complete(f"Question: {case.input['question']}\nAnswer: {answer}", system=JUDGE_SYSTEM).text
    return Score("answers_question", 1.0 if reply.upper().startswith("YES") else 0.0, reply)


def score_sample(log: list[dict], rate: float = SAMPLE_RATE, name: str = "online") -> RunResult:
    """The 'task' is a lookup: the system already ran, in production."""
    cases = [
        Case(id=t["trace_id"], input=t, tags=[t["variant"], t["question_type"], f"day-{t['day']:02d}"])
        for t in log if sampled(t["trace_id"], rate)
    ]
    return run_eval(name, lambda trace: trace["answer"], cases, [has_citation, numbers_grounded, answers_question], max_workers=8)


def main() -> None:
    log = generate()
    run = score_sample(log)
    print(f"logged traces: {len(log)}   sampled at {SAMPLE_RATE:.0%}: {len(run.results)}   judge calls: {len(run.results)}")
    print(f"\n{'scorer':<20}{'all':>7}{'control':>9}{'treatment':>11}{'single':>8}{'multi':>7}")
    for scorer in SCORERS:
        row = [run.mean(scorer)] + [run.mean(scorer, tag) for tag in ("control", "treatment", "single", "multi")]
        print(f"{scorer:<20}{row[0]:>7.2f}{row[1]:>9.2f}{row[2]:>11.2f}{row[3]:>8.2f}{row[4]:>7.2f}")
    n_multi = sum("multi" in r.case.tags for r in run.results)
    print(f"\nmulti-document traces in the sample: {n_multi}")

    worst = run.failures("numbers_grounded")[0]
    print(f"\nexample failure {worst.case.id}:")
    print(f"  Q: {worst.case.input['question']}")
    print(f"  context: {worst.case.input['context']}")
    print(f"  A: {worst.output}")
    print(f"  {worst.score('numbers_grounded').reason}")


if __name__ == "__main__":
    main()
