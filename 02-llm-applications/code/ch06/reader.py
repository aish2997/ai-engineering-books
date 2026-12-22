"""The scripted "reader" model for this chapter, and the grading of its answers.

A real model reads the prompt. This one looks the question up in
data/questions.json to learn which clauses hold the answer, then checks where
those clauses sit in the prompt it was given and which instructions came with
them. From that it decides whether to answer correctly, answer from a
similar-looking clause, give half an answer, or abstain. The rules are in
`reader_policy`. They are written to imitate published findings about long
contexts (see the chapter); they are not measurements of any model.
"""

from __future__ import annotations

import re
from typing import Sequence

from common import Message, Reply, ScriptedModel, ToolSpec, estimate_tokens, get_model
from common.llm import Model

from .contract import load_questions

LARGE_CONTEXT_TOKENS = 3000  # scaled down to suit the book's short contract
NOT_IN_CONTEXT = "NOT IN CONTEXT"
MADE_UP = "The agreement does not say so in terms, but the usual position is 14 days."  # default invention


def _clause_positions(prompt: str) -> dict[int, float]:
    """Where each clause starts, as a fraction of the prompt (0.0 = top, 1.0 = bottom)."""
    found = re.finditer(r'^(?:<clause number="(\d+)"|(\d+)\. [A-Z])', prompt, re.MULTILINE)
    return {int(m.group(1) or m.group(2)): m.start() / len(prompt) for m in found}


def reader_policy(messages: Sequence[Message], system: str, tools: Sequence[ToolSpec]) -> str:
    prompt = messages[-1]["content"]
    item = next((q for q in load_questions() if q["question"] in prompt), None)
    if item is None:
        return NOT_IN_CONTEXT

    where = _clause_positions(prompt)
    large = estimate_tokens(system + prompt) > LARGE_CONTEXT_TOKENS
    question_last = prompt.rfind(item["question"]) > prompt.rfind("</contract>") > 0
    quote_first = "<quotes>" in prompt
    may_abstain = NOT_IN_CONTEXT in prompt

    def with_quotes(answer: str, quotes: list[list[str]]) -> str:
        if not quote_first:
            return answer
        lines = "\n".join(f'[{ref}] "{text}"' for ref, text in quotes)
        return f"<quotes>\n{lines}\n</quotes>\n<answer>{answer}</answer>"

    # 1. The clause that holds the answer was not provided.
    if any(n not in where for n in item["needs"]):
        if may_abstain:
            return NOT_IN_CONTEXT
        if any(n in where for n in item["confusable"]):
            return item["wrong"]
        return item.get("made_up", MADE_UP)  # nothing relevant in view: a plausible invention

    if large:
        # 2. In a large context, text near the top is attended to, and so is text near the
        #    bottom. Putting the question last widens the attended zone at the bottom.
        low, high = (0.15, 0.70) if question_last else (0.15, 0.85)
        buried = any(low < where[n] < high for n in item["needs"])
        distractor = any(n in where for n in item["confusable"])
        two_part = len(item["needs"]) > 1

        if quote_first:
            # 3. Quoting first finds a buried clause, but with two clauses to find in a
            #    large context the model stops after the first.
            if two_part:
                return with_quotes(item["partial"], item["quotes"][:1])
        elif buried and two_part:
            return item["partial"]
        elif buried and distractor:
            return item["wrong"]

    return with_quotes(item["answer"], item["quotes"])


def reader_model() -> Model:
    return get_model(ScriptedModel(reader_policy, name="lexa-scripted"))


def final_answer(text: str) -> str:
    """The part of a reply the user sees: the <answer> if there is one."""
    match = re.search(r"<answer>(.*?)</answer>", text, re.DOTALL)
    return match.group(1).strip() if match else text.strip()


def grade(item: dict, reply: Reply) -> str:
    """'correct', 'abstained' or 'wrong', by checking for the facts the answer must contain."""
    answer = final_answer(reply.text)
    if answer == NOT_IN_CONTEXT:
        return "abstained"
    return "correct" if all(fact in answer for fact in item["must_include"]) else "wrong"
