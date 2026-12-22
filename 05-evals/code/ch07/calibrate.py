"""Use the adjudicated labels as the calibration set for the LLM judge.

    python -m ch07.calibrate

Compares the existing judge with the lawyers' final labels, shows which
failure categories it misses, then runs a second judge whose rubric was
extended from the reviewers' notes.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path

from common import ScriptedModel, get_model

from ch07.agreement import cohens_kappa, load_jsonl, raw_agreement

DATA = Path(__file__).parent / "data"

RUBRIC_V1 = (
    "You are grading an answer about a contract clause against the source passage.\n"
    "FAIL if the answer misstates the passage, cites a clause that is not in it, or adds a term that is not in it.\n"
    "Otherwise PASS. Reply 'PASS' or 'FAIL: <reason>'."
)
# One criterion added, taken from the lawyers' notes.
RUBRIC_V2 = RUBRIC_V1.replace(
    "Otherwise PASS.",
    "FAIL if the answer relies on a statute or rule from a jurisdiction other than the contract's governing law.\n"
    "Otherwise PASS.",
)


def judge_prompt(answer: dict, with_governing_law: bool) -> str:
    law = f"Governing law of the contract: {answer['governing_law']}\n" if with_governing_law else ""
    return f"{law}Question: {answer['question']}\nSource passage: {answer['source']}\nAnswer: {answer['answer']}"


# Phrases that tie a statement of law to a jurisdiction.
MARKERS = {
    "California": ["California"],
    "England and Wales": ["English law", "Unfair Contract Terms Act", "Late Payment of Commercial Debts"],
    "New York": ["New York law"],
}


def make_scripted_judge(answers: list[dict]) -> ScriptedModel:
    """Replays the verdicts recorded from the first judge. When the prompt
    states the governing law, it also notices a statute from elsewhere,
    which a real model can only do if it is told the governing law."""
    recorded = {a["answer"]: a["judge_v1"] for a in answers}

    def reply(prompt: str, system: str) -> str:
        text = prompt.split("Answer: ", 1)[1]
        if prompt.startswith("Governing law of the contract: "):
            law = prompt.splitlines()[0].split(": ", 1)[1]
            for jurisdiction, phrases in MARKERS.items():
                if jurisdiction != law and any(p in text for p in phrases):
                    return f"FAIL: relies on {jurisdiction} law; the contract is governed by {law} law"
        return "PASS" if recorded[text] == "pass" else "FAIL: does not match the source passage"

    return ScriptedModel(reply, name="scripted-judge")


def run_judge(answers: list[dict], rubric: str, with_governing_law: bool) -> dict[str, str]:
    model = get_model(make_scripted_judge(answers))
    verdicts = {}
    for a in answers:
        text = model.complete(judge_prompt(a, with_governing_law), system=rubric).text
        verdicts[a["id"]] = "pass" if text.strip().upper().startswith("PASS") else "fail"
    return verdicts


def report(name: str, judge: dict[str, str], human: dict[str, dict]) -> None:
    pairs = [(human[i]["label"], judge[i]) for i in sorted(human)]
    counts = Counter(pairs)
    fails, passes = counts[("fail", "fail")] + counts[("fail", "pass")], counts[("pass", "pass")] + counts[("pass", "fail")]
    print(name)
    print(f"  agreement with lawyers  {raw_agreement(pairs):.1%}   kappa {cohens_kappa(pairs):.2f}")
    print(f"  bad answers caught      {counts[('fail', 'fail')]}/{fails}")
    print(f"  good answers passed     {counts[('pass', 'pass')]}/{passes}")
    print("  caught, by the lawyers' failure category:")
    categories = Counter(h["category"] for h in human.values() if h["label"] == "fail")
    for category, total in categories.most_common():
        caught = sum(1 for i, h in human.items() if h["category"] == category and judge[i] == "fail")
        print(f"    {category:<22}{caught}/{total}")


def main() -> None:
    answers = load_jsonl(DATA / "answers.jsonl")
    human = {r["answer_id"]: r for r in load_jsonl(DATA / "adjudicated.jsonl")}
    report("Judge v1 (passage only)", run_judge(answers, RUBRIC_V1, with_governing_law=False), human)
    print()
    report("Judge v2 (governing law in the prompt and the rubric)", run_judge(answers, RUBRIC_V2, with_governing_law=True), human)


if __name__ == "__main__":
    main()
