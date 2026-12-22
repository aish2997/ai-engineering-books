"""Step 4: an LLM judge for legal correctness, and its agreement with lawyers."""

from __future__ import annotations

import json
import re

from common import ScriptedModel, get_model
from evalkit import Case, Score

from .lexa import DATA

# First attempt: no reference answer, no rules. The judge can only ask itself
# whether the answer *looks* right.
RUBRIC_V1 = """You are reviewing a legal assistant.
Is the answer below correct, well supported and helpful?
Reply with VERDICT: PASS or VERDICT: FAIL, then REASON: one sentence."""

# Second attempt, written with the lawyers after reading the disagreements.
RUBRIC_V2 = """You are checking a legal assistant's answer against a reference answer written by a practising lawyer.
Mark FAIL if any of these is true:
1. A figure, period, date or amount in the reference is missing from the answer or differs from it.
2. The reference states an exception or a condition and the answer leaves it out.
3. The reference says the contract does not address the question and the answer gives one anyway, or the reverse.
4. The answer is about a different obligation from the one in the reference.
Otherwise mark PASS. Ignore style and length.
Reply with VERDICT: PASS or VERDICT: FAIL, then REASON: one sentence."""

RUBRICS = {"rubric v1": RUBRIC_V1, "rubric v2": RUBRIC_V2}


def judge_prompt(question: str, answer: str, reference: str | None) -> str:
    ref = f"Reference answer: {reference}\n" if reference else ""
    return f"Question: {question}\n{ref}Answer to check:\n{answer}"


def _numbers(text: str) -> set[str]:
    return {n.rstrip("%") for n in re.findall(r"\d+(?:[.,]\d+)*%?", text)}


def _content(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z]+", text.lower()) if len(w) >= 5}


CONDITION_WORDS = ("except", "does not apply", "only if", "unless")


def scripted_judge(prompt: str, system: str) -> str:
    """Stand-in for the judge model. What it checks depends on the rubric."""
    answer = prompt.split("Answer to check:\n", 1)[1]
    refused = "not found in the contract" in answer.lower()
    reference = re.search(r"^Reference answer: (.*)$", prompt, re.M)

    if "reference answer" not in system or reference is None:
        # Vague rubric: rewards anything fluent with a quote and a citation,
        # and has no way to tell whether a refusal was the right call.
        if refused or re.search(r'QUOTE: ".+" \[', answer):
            return "VERDICT: PASS\nREASON: The answer is clear and appears supported."
        return "VERDICT: FAIL\nREASON: The answer gives no supporting quote."

    ref = reference.group(1)
    unanswerable = "does not address" in ref
    if refused != unanswerable:
        why = "The answer invents a position the contract does not take." if unanswerable else "The answer refuses although the contract covers this."
        return f"VERDICT: FAIL\nREASON: {why}"
    if unanswerable:
        return "VERDICT: PASS\nREASON: The answer correctly says the contract is silent."
    missing = _numbers(ref) - _numbers(answer)
    if missing:
        return f"VERDICT: FAIL\nREASON: The answer lacks or changes {', '.join(sorted(missing))} from the reference."
    has_condition = any(w in ref.lower() for w in CONDITION_WORDS)
    if has_condition and not any(w in answer.lower() for w in CONDITION_WORDS):
        return "VERDICT: FAIL\nREASON: The answer omits the exception or condition in the reference."
    # With no figure and no condition to check, fall back to comparing the wording.
    if not _numbers(ref) and not has_condition and len(_content(ref) & _content(answer)) < len(_content(ref)) / 2:
        return "VERDICT: FAIL\nREASON: The answer is about a different obligation."
    return "VERDICT: PASS\nREASON: The answer matches the reference on every material point."


JUDGE_MODEL = get_model(ScriptedModel(scripted_judge, name="judge"))


def judge(question: str, answer: str, reference: str, rubric: str = RUBRIC_V2) -> tuple[bool, str]:
    shown_reference = reference if "reference answer" in rubric else None
    reply = JUDGE_MODEL.complete(judge_prompt(question, answer, shown_reference), system=rubric).text
    reason = reply.split("REASON:", 1)[-1].strip()
    return "VERDICT: PASS" in reply, reason


def legal_correct(case: Case, out: dict) -> Score:
    """The scorer the rest of the programme uses: the calibrated judge."""
    ok, reason = judge(case.input["question"], out["text"], case.expected["reference"])
    return Score("legal_correct", 1.0 if ok else 0.0, "" if ok else reason)


# --- agreement with the lawyers' labels -------------------------------------

def load_labels() -> list[dict]:
    return [json.loads(line) for line in (DATA / "lawyer_labels.jsonl").read_text().splitlines() if line.strip()]


def cohen_kappa(a: list[bool], b: list[bool]) -> float:
    n = len(a)
    observed = sum(x == y for x, y in zip(a, b)) / n
    pa, pb = sum(a) / n, sum(b) / n
    expected = pa * pb + (1 - pa) * (1 - pb)
    return (observed - expected) / (1 - expected) if expected < 1 else 1.0


def agreement(rubric: str, rows: list[dict]) -> dict:
    lawyer = [r["label"] == "correct" for r in rows]
    verdicts = [judge(r["question"], r["answer"], r["reference"], rubric)[0] for r in rows]
    bad = [j for j, l in zip(verdicts, lawyer) if not l]  # judge verdicts on answers the lawyer rejected
    good = [j for j, l in zip(verdicts, lawyer) if l]
    return {
        "n": len(rows),
        "agree": sum(j == l for j, l in zip(verdicts, lawyer)) / len(rows),
        "kappa": cohen_kappa(verdicts, lawyer),
        "caught": (bad.count(False), len(bad)),
        "accepted": (good.count(True), len(good)),
        "disagreements": [(r["id"], "PASS" if j else "FAIL", r["label"]) for r, j, l in zip(rows, verdicts, lawyer) if j != l],
    }


def main() -> dict:
    rows = load_labels()
    check = [r for r in rows if r["part"] == "check"]
    print(f"Judge agreement with lawyer labels ({len(rows)} answers, {sum(r['label'] == 'correct' for r in rows)} labelled correct)")
    print(f"  {'rubric':<22} {'n':>3} {'agree':>6} {'kappa':>6}  {'bad answers caught':>18}  {'good answers passed':>19}")
    for name, rubric, subset in [("rubric v1", RUBRIC_V1, rows), ("rubric v2", RUBRIC_V2, rows), ("rubric v2, check half", RUBRIC_V2, check)]:
        a = agreement(rubric, subset)
        print(
            f"  {name:<22} {a['n']:>3} {a['agree']:>6.2f} {a['kappa']:>6.2f}  "
            f"{a['caught'][0]:>8}/{a['caught'][1]:<9}  {a['accepted'][0]:>9}/{a['accepted'][1]:<9}"
        )
    final = agreement(RUBRIC_V2, rows)
    print("  rubric v2 disagreements (answer, judge, lawyer):")
    for d in final["disagreements"]:
        print(f"    {d[0]:<8} judge {d[1]}, lawyer {d[2]}")
    return final


if __name__ == "__main__":
    main()
