"""Generation scorers: groundedness, citation accuracy and answer relevance.

Each one asks a judge model a narrow yes/no question. Offline, the judge is a
`ScriptedModel` that replays verdicts written by hand for every sentence the
scripted generator can produce (the `support` lists in
data/scripted_answers.json). That makes it a perfect judge, which a real one
is not: calibrate a live judge against human labels as in Chapter 6.
"""

from __future__ import annotations

import json
import re

from ch09.corpus import DATA, Chunk
from ch09.pipeline import CITATION, REFUSAL, format_context
from common import ScriptedModel, get_model
from common.llm import Model

CLAIM_PROMPT = """You are checking one claim against source passages.

Passages:
{context}

Claim: {claim}

Is every part of the claim stated in, or directly computable from, the passages?
Do not use outside knowledge. Reply with one word: SUPPORTED or UNSUPPORTED."""

RELEVANCE_PROMPT = """Question: {question}

Answer: {answer}

Does the answer address the question that was asked, whether or not it is correct?
Reply with one word: YES or NO."""


def is_refusal(answer: str) -> bool:
    return answer.strip().startswith(REFUSAL[:20])


def split_sentences(answer: str) -> list[tuple[str, list[str]]]:
    """Split an answer into (sentence without citations, cited chunk ids)."""
    parts = re.split(r"(?<=\])\s+|(?<=[.!?])\s+(?=[A-Z])", answer.strip())
    sentences: list[tuple[str, list[str]]] = []
    for part in parts:
        text = CITATION.sub("", part).strip()
        cites = CITATION.findall(part)
        if text:
            sentences.append((text, cites))
        elif sentences:  # a citation that followed a sentence break
            sentences[-1][1].extend(cites)
    return sentences


def _scripted_judge() -> ScriptedModel:
    script = json.loads((DATA / "scripted_answers.json").read_text())
    support: dict[str, list[str]] = {}
    off_topic: set[str] = set()
    for variants in script.values():
        for variant in variants:
            for sentence in variant["sentences"]:
                support[sentence["text"]] = sentence["support"]
                if variant.get("on_topic") is False:
                    off_topic.add(sentence["text"])

    def reply(prompt: str, system: str) -> str:
        if prompt.startswith("Question:"):
            answer = prompt.split("Answer: ", 1)[1].split("\n", 1)[0]
            return "NO" if any(text in answer for text in off_topic) else "YES"
        claim = prompt.split("Claim: ", 1)[1].split("\n", 1)[0]
        passages = set(CITATION.findall(prompt.split("Claim: ", 1)[0]))
        # A claim is supported if one of its labelled evidence sets is present.
        ok = any(set(option.split("+")) <= passages for option in support[claim])
        return "SUPPORTED" if ok else "UNSUPPORTED"

    return ScriptedModel(reply, name="scripted-judge")


def get_judge() -> Model:
    return get_model(_scripted_judge())


def claim_supported(judge: Model, claim: str, passages: list[Chunk]) -> bool:
    prompt = CLAIM_PROMPT.format(context=format_context(passages), claim=claim)
    return judge.complete(prompt).text.strip().upper().startswith("SUPPORTED")


def groundedness(judge: Model, answer: str, context: list[Chunk]) -> tuple[float, list[str]]:
    """Fraction of claims the retrieved context supports, and the ones it does not."""
    if is_refusal(answer):
        return 1.0, []  # a refusal makes no claims
    claims = [text for text, _ in split_sentences(answer)]
    unsupported = [c for c in claims if not claim_supported(judge, c, context)]
    return 1 - len(unsupported) / len(claims), unsupported


def citation_accuracy(
    judge: Model, answer: str, retrieved: list[str], chunks: dict[str, Chunk]
) -> tuple[float, list[str]]:
    """Fraction of sentences whose cited passages support them, and the problems."""
    if is_refusal(answer):
        return 1.0, []
    problems: list[str] = []
    sentences = split_sentences(answer)
    for text, cites in sentences:
        if not cites:
            problems.append(f"no citation: {text}")
        elif missing := [c for c in cites if c not in retrieved]:
            problems.append(f"cites {missing}, which was not retrieved: {text}")
        elif not claim_supported(judge, text, [chunks[c] for c in cites]):
            problems.append(f"{cites} does not support: {text}")
    return 1 - len(problems) / len(sentences), problems


def answer_relevant(judge: Model, question: str, answer: str) -> bool:
    if is_refusal(answer):
        return True
    reply = judge.complete(RELEVANCE_PROMPT.format(question=question, answer=answer))
    return reply.text.strip().upper().startswith("YES")
