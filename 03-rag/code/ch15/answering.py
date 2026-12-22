"""Answering: a cited answer that is checked before it is shown, or an abstention.

Three checks, in order, each of which can turn an answer into an abstention:
the model said it does not know; the citation does not hold up against the
source; a judge says the cited sentence does not answer the question.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Sequence

from common import Message, Model, Reply, ScriptedModel, ToolSpec
from ragkit import Chunk, Doc

from .rerank import concepts

ABSTAIN = "I can't answer that from the documents you have access to."
_CITED = re.compile(r"^(?P<claim>.*?)\s*\[(?P<id>[^\[\]]+)\]\s*$", re.S)
_NUMBER = re.compile(r"\d[\d,]*(?:\.\d+)?")


@dataclass
class Citation:
    chunk_id: str
    doc_id: str
    section: str
    quote: str
    start: int  # character offsets of the quote in the document
    end: int
    doc_version: str


def _flat(text: str) -> str:
    return " ".join(text.split())


def verify(reply_text: str, chunks: Sequence[Chunk], docs: dict[str, Doc]) -> tuple[Citation | None, str]:
    """Check the model's citation against the sources it was given.

    Returns the citation, or None and the reason it failed.
    """
    match = _CITED.match(reply_text.strip())
    if not match:
        return None, "no citation"
    claim, cited_id = _flat(match["claim"]), match["id"]
    chunk = next((c for c in chunks if c.id == cited_id), None)
    if chunk is None:
        return None, f"cited id was not among the sources: {cited_id}"
    source = _flat(chunk.text)
    missing = [n for n in _NUMBER.findall(claim) if n not in _NUMBER.findall(source)]
    if missing:
        return None, f"numbers not in the source: {', '.join(missing)}"
    if claim not in source:
        return None, "quoted text is not in the cited source"
    start = docs[chunk.doc_id].text.find(claim)
    return Citation(chunk.id, chunk.doc_id, chunk.section, claim, start, start + len(claim), chunk.meta["doc_version"]), ""


# --- the support judge --------------------------------------------------------

JUDGE_SYSTEM = (
    "You are checking an answer before it is shown. Given a question and a sentence quoted from a document, "
    "reply SUPPORTED if the sentence states the answer to the question, otherwise UNSUPPORTED."
)
_FORECAST = re.compile(r"\b(expects?|next quarter|outlook|guidance|forecast)\b", re.I)
_ASKED = [
    re.compile(r"^who is the (?P<thing>\w+)", re.I),
    re.compile(r"^(?i:what (?:is|was)) (?:[A-Z][\w-]*\s?)+'s (?P<thing>[a-z ]+?)(?: in | at | for |\?|$)"),
]


def judge_model(forecast_rule: bool = True) -> ScriptedModel:
    """An offline stand-in for a judge model, and a narrow one.

    It knows two ways a real sentence can fail to answer a question:

    * the question names the thing it wants ("Who is the chair ...", "What is
      Vintra Software's share price?") and the sentence does not mention that
      thing, or a synonym from the toy concept list;
    * the sentence is a forecast ("expects ... next quarter") and the question
      does not ask for one.

    Everything else it passes, which is its weakness.
    """

    def policy(messages: Sequence[Message], system: str, tools: Sequence[ToolSpec]) -> str:
        prompt = str(messages[-1]["content"])
        question, quote = prompt.split("\nQuote: ", 1)
        question = question.removeprefix("Question: ").strip()
        if forecast_rule and _FORECAST.search(quote) and not _FORECAST.search(question):
            return "UNSUPPORTED"
        for pattern in _ASKED:
            match = pattern.search(question)
            if match and not concepts(match["thing"]) <= concepts(quote):
                return "UNSUPPORTED"
        return "SUPPORTED"

    return ScriptedModel(policy, name="judge")


def supported(model: Model, question: str, quote: str) -> tuple[bool, Reply]:
    reply = model.complete(f"Question: {question}\nQuote: {quote}", system=JUDGE_SYSTEM)
    return reply.text.strip().upper() == "SUPPORTED", reply
