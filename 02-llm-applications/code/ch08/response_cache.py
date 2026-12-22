"""Response caching: reuse a whole answer instead of calling the model.

An exact cache is safe and hits rarely. A semantic cache hits more often and
can serve the wrong answer. The similarity here is word overlap, a toy
stand-in for the embedding similarity a real semantic cache uses.

Run from the code/ folder:  python -m ch08.response_cache
"""

from __future__ import annotations

import hashlib
import json
import re
from typing import Sequence

from common import Message, Model, ScriptedModel, get_model

ANSWERS = {"q3": "Q3 2026 revenue was $412.6 million.", "q2": "Q2 2026 revenue was $391.0 million."}


def scripted() -> Model:
    def policy(messages: Sequence[Message], system: str, tools: Sequence[dict]) -> str:
        q = messages[-1]["content"].lower()
        return ANSWERS["q2"] if "q2" in q else ANSWERS["q3"]

    return get_model(ScriptedModel(policy, name="kvartal-scripted"))


def exact_key(model: str, system: str, question: str, scope: str) -> str:
    """Everything that can change the answer goes into the key, including whose data it is."""
    return hashlib.sha256(json.dumps([model, system, question, scope]).encode()).hexdigest()


def words(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", text.lower()))


def similarity(a: str, b: str) -> float:
    return len(words(a) & words(b)) / len(words(a) | words(b))


class CachedQA:
    def __init__(self, model: Model, semantic_threshold: float | None = None) -> None:
        self.model, self.threshold = model, semantic_threshold
        self.exact: dict[str, str] = {}
        self.seen: list[tuple[str, str, str]] = []  # (scope, question, answer)
        self.calls = 0

    def ask(self, question: str, scope: str, system: str = "Answer from the filing.") -> tuple[str, str]:
        key = exact_key("kvartal-scripted", system, question, scope)
        if key in self.exact:
            return self.exact[key], "exact hit"
        if self.threshold is not None:
            scored = [(similarity(question, q), q, a) for s, q, a in self.seen if s == scope]
            if scored and max(scored)[0] >= self.threshold:
                score, matched, answer = max(scored)
                return answer, f"semantic hit ({score:.2f}) on \"{matched}\""
        self.calls += 1
        answer = self.model.complete(question, system=system).text
        self.exact[key] = answer
        self.seen.append((scope, question, answer))
        return answer, "model call"


QUESTIONS = [
    "What was revenue in Q3 2026?",
    "What was revenue in Q3 2026?",
    "what was the revenue in Q3 2026",
    "What was revenue in Q2 2026?",
]


def main() -> None:
    for label, threshold in (("exact only", None), ("exact + semantic, threshold 0.7", 0.7)):
        qa = CachedQA(scripted(), threshold)
        print(label)
        for q in QUESTIONS:
            answer, how = qa.ask(q, scope="tenant:northwind/filing:10-Q-2026-Q3")
            wrong = "   <-- WRONG" if ("Q2" in q) != ("Q2" in answer) else ""
            print(f"  {q:<34} {answer:<38} {how}{wrong}")
        print(f"  model calls: {qa.calls} of {len(QUESTIONS)}\n")


if __name__ == "__main__":
    main()
