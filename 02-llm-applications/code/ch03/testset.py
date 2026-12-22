"""The fixed test set for the refund prompt: 12 questions and their checks."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

from common import Model

from .templates import PromptTemplate

QUESTIONS = Path(__file__).parent / "data" / "questions.jsonl"
MAX_WORDS = 60


@dataclass
class Case:
    id: str
    question: str
    must: list[str]
    must_not: list[str]
    note: str = ""


@dataclass
class Result:
    case: Case
    raw: str  # everything the model returned
    answer: str  # the part shown to the customer
    problems: list[str] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return not self.problems


def load_cases() -> list[Case]:
    return [Case(**json.loads(line)) for line in QUESTIONS.read_text().splitlines() if line.strip()]


def extract_answer(text: str) -> str:
    """If the reply uses <answer> tags, keep only what is inside them."""
    match = re.search(r"<answer>(.*?)</answer>", text, flags=re.S)
    return (match.group(1) if match else text).strip()


def check(case: Case, answer: str) -> list[str]:
    """Return the reasons this answer fails; an empty list is a pass."""
    low = answer.lower()
    problems = [f"missing '{m}'" for m in case.must if m.lower() not in low]
    problems += [f"contains '{m}'" for m in case.must_not if m.lower() in low]
    words = len(answer.split())
    if words > MAX_WORDS:
        problems.append(f"{words} words (limit {MAX_WORDS})")
    if "**" in answer or re.search(r"^\s*[-#*] ", answer, flags=re.M):
        problems.append("contains Markdown")
    return problems


def run(template: PromptTemplate, model: Model, policy: str) -> list[Result]:
    """Run one prompt version over every case."""
    results = []
    for case in load_cases():
        values = {"question": case.question, "policy": policy}
        system, user = template.render(**{k: v for k, v in values.items() if k in template.variables()})
        reply = model.complete(user, system=system)
        answer = extract_answer(reply.text)
        results.append(Result(case, reply.text, answer, check(case, answer)))
    return results
