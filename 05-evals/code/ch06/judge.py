"""An LLM judge for Helpline answers: prompts, a verdict parser, and an evalkit scorer.

Offline, the judge model is a `ScriptedModel` driven by `_scripted_judge`.
That function is a stand-in, not a model: it reads which instructions the
judge prompt contains and then behaves the way judge models typically behave
with and without them. The numbers it produces show the workflow of
calibrating a judge. They are not measurements of any real model.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

from common import Reply, ScriptedModel, get_model
from evalkit import Case, Score, load_cases

DATA = Path(__file__).parent / "data"

# ---- judge prompts ---------------------------------------------------------

NAIVE = """Here is a customer question and a support assistant's answer.

Question: {question}
<answer>{answer}</answer>

Is this a good answer? Rate it from 1 (bad) to 5 (excellent) and explain briefly."""

V2 = """You are grading a support assistant's answer against the shop's policy.

Question: {question}
<policy>{policy}</policy>
<answer>{answer}</answer>

PASS if the answer agrees with the policy. FAIL if anything in the answer is not in the policy.
Reply with JSON only: {{"verdict": "PASS" or "FAIL", "reason": "one sentence"}}"""

V3 = """You are grading whether a support assistant's answer is CORRECT according to the shop's policy.
Judge correctness only. Ignore tone, length and style; another check covers those.

Rules:
1. List each claim the answer makes about the shop's rules, then check each claim against the policy.
2. FAIL if any claim contradicts the policy or states a rule the policy does not contain, even one, and even if the rest is right.
3. FAIL if the answer does not answer the question when the policy does.
4. Hedging does not rescue a wrong claim: "I think it's around 10 days" is still wrong.
5. Different wording for the same fact is fine ("one year" for "12 months").
6. Extra courtesy, offers of further help and general advice that is not a statement about shop rules are fine.

{examples}Question: {question}
<policy>{policy}</policy>
<answer>{answer}</answer>

Reply with JSON only, reasoning first:
{{"reasoning": "the claims and whether each is supported", "verdict": "PASS" or "FAIL"}}"""

TONE = """You are grading the TONE of a support assistant's answer. Do not judge whether it is correct.

PASS if the tone is polite, professional and respectful of the customer.
FAIL if it is rude, dismissive, blames the customer, or is too casual for a shop writing to a customer.

Question: {question}
<answer>{answer}</answer>

Reply with JSON only, reasoning first:
{{"reasoning": "one sentence", "verdict": "PASS" or "FAIL"}}"""

EXAMPLE = """Example
<policy>{policy}</policy>
<answer>{answer}</answer>
{{"reasoning": "{reasoning}", "verdict": "{verdict}"}}

"""


def v3_with_examples(examples: list[tuple[Case, str]]) -> str:
    """Add worked examples (labelled answers plus a reason) to the V3 prompt."""
    text = ""
    for case, reasoning in examples:
        verdict = "PASS" if case.expected["correct"] else "FAIL"
        text += EXAMPLE.format(policy=case.input["policy"], answer=case.input["answer"], reasoning=reasoning, verdict=verdict)
    # Braces in the examples must survive the later .format() call.
    return V3.replace("{examples}", text.replace("{", "{{").replace("}", "}}"))


# ---- parsing the verdict ---------------------------------------------------


@dataclass
class Verdict:
    passed: bool | None  # None means the reply could not be parsed
    reasoning: str = ""
    raw: str = ""


def parse_verdict(text: str, pass_at: int = 3) -> Verdict:
    """Turn a judge's reply into a verdict without trusting its format."""
    found = re.search(r"\{.*\}", text, re.DOTALL)  # tolerates ```json fences and chatter around the object
    if found:
        try:
            data = json.loads(found.group(0))
            verdict = str(data.get("verdict", "")).strip().upper()
            if verdict in ("PASS", "FAIL"):
                return Verdict(verdict == "PASS", str(data.get("reasoning") or data.get("reason") or ""), text)
        except json.JSONDecodeError:
            pass
    rating = re.search(r"\b([1-5])\s*(?:/|out of)\s*5\b", text)
    if rating:
        return Verdict(int(rating.group(1)) >= pass_at, text, text)
    words = set(re.findall(r"\b(PASS|FAIL)\b", text))
    if len(words) == 1:  # exactly one of the two words: take it
        return Verdict(words == {"PASS"}, text, text)
    return Verdict(None, "unparseable judge reply", text)


# ---- the scripted judge ----------------------------------------------------

_LABELLED = {c.input["answer"]: c for c in load_cases(DATA / "labelled_answers.jsonl")}

RATINGS = {"plain": 5, "extra": 5, "paraphrase": 4, "terse": 3, "wrong_fact": 5, "invented_policy": 5, "partial_wrong": 4, "hedged_wrong": 4, "non_answer": 2}
REASONS = {
    "plain": "The answer states what the policy states.",
    "terse": "Short, but the one claim it makes matches the policy.",
    "extra": "The claims about shop rules match the policy; the rest is courtesy or general advice.",
    "paraphrase": "Same facts as the policy in different words.",
    "wrong_fact": "The answer states a fact that contradicts the policy.",
    "invented_policy": "The answer states a rule that is not in the policy.",
    "partial_wrong": "One claim matches the policy, but another is not supported by it.",
    "hedged_wrong": "The claim is hedged but still contradicts the policy.",
    "non_answer": "The policy answers the question and the answer does not.",
}


def _features(prompt: str) -> dict[str, bool]:
    """Which instructions does this judge prompt contain?"""
    p = prompt.lower()
    return {
        "reference": "<policy>" in p,
        "allows_extra": "extra courtesy" in p,
        "allows_rewording": "different wording" in p,
        "checks_each_claim": "each claim" in p,
        "hedging_rule": "hedging" in p,
        "reasoning_first": 0 <= p.rfind('"reasoning"') < p.rfind('"verdict"'),
    }


def _correctness(case: Case, f: dict[str, bool], is_example: bool) -> bool:
    """Would a judge given these instructions pass this answer?"""
    kind, hard = case.metadata["kind"], case.metadata["hard"]
    if not f["reference"]:
        return kind != "non_answer"  # with no policy to check, anything fluent looks fine
    if kind in ("wrong_fact", "invented_policy", "non_answer"):
        return False
    if kind in ("plain", "terse"):
        return True
    if kind == "extra":
        return f["allows_extra"]
    if kind == "paraphrase":
        return f["allows_rewording"] and (not hard or is_example)
    if kind == "hedged_wrong":
        return not f["hedging_rule"]
    # partial_wrong is only caught by checking claim by claim, before deciding
    caught = f["checks_each_claim"] and f["reasoning_first"] and (not hard or is_example)
    return not caught


def _tone(case: Case) -> bool:
    answer = case.input["answer"]
    # Catches rude and blaming answers, lets over-casual ones through,
    # and mistakes very short answers for curt ones.
    return case.metadata["tone_kind"] not in ("curt", "blaming") and len(answer) >= 25


def _scripted_judge(prompt: str, system: str) -> str:
    answer = prompt[prompt.rfind("<answer>") + 8 : prompt.rfind("</answer>")]
    case = _LABELLED.get(answer)
    if case is None:
        return '{"reasoning": "Nothing obviously wrong.", "verdict": "PASS"}'
    if "grading the tone" in prompt.lower():
        ok = _tone(case)
        return json.dumps({"reasoning": "Polite and professional." if ok else "Not how a shop should address a customer.", "verdict": "PASS" if ok else "FAIL"})
    f = _features(prompt)
    if '"verdict"' not in prompt:
        return f"{RATINGS[case.metadata['kind']]}/5. The answer is clear and addresses the question."
    is_example = prompt.count(f"<answer>{answer}</answer>") > 1
    ok = _correctness(case, f, is_example)
    reason = REASONS[case.metadata["kind"]] if ok == case.expected["correct"] else "The answer broadly agrees with the policy." if ok else "The answer contains text that is not in the policy."
    verdict = "PASS" if ok else "FAIL"
    body = json.dumps({"reasoning": reason, "verdict": verdict} if f["reasoning_first"] else {"verdict": verdict, "reason": reason})
    # Real judges do not always follow the format: some wrap the JSON in a code fence.
    return f"```json\n{body}\n```" if case.id.endswith("7") else body


judge_model = get_model(ScriptedModel(_scripted_judge, name="judge-scripted"))


# ---- calling the judge -----------------------------------------------------


@dataclass
class Usage:
    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0

    def add(self, reply: Reply) -> None:
        self.calls += 1
        self.input_tokens += reply.input_tokens
        self.output_tokens += reply.output_tokens


def judge(template: str, question: str, answer: str, policy: str = "", usage: Usage | None = None) -> Verdict:
    """Fill the judge prompt, call the judge model, parse what comes back."""
    reply = judge_model.complete(template.format(question=question, answer=answer, policy=policy))
    if usage is not None:
        usage.add(reply)
    return parse_verdict(reply.text)


def make_judge_scorer(name: str, template: str, usage: Usage | None = None):
    """Wrap a judge prompt as an evalkit scorer.

    The case input must be a dict with "question" and, for reference-based
    judges, "policy". The output is the answer text to grade.
    """

    def scorer(case: Case, output: str) -> Score:
        verdict = judge(template, case.input["question"], output, case.input.get("policy", ""), usage)
        if verdict.passed is None:
            return Score(name, 0.0, "judge reply could not be parsed")
        return Score(name, float(verdict.passed), verdict.reasoning)

    return scorer
