"""A small RAG pipeline: retrieve chunks, then ask a model to answer from them.

The generator is a `ScriptedModel`, so the pipeline runs offline and gives the
same answers every time. Its replies live in data/scripted_answers.json and
depend on which chunks reached the prompt, the way a real model's would. Some
replies are wrong on purpose: a miscalculated change, a sentence the context
does not support, a citation to the wrong chunk.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Protocol

from ch09.corpus import DATA, Chunk
from common import ScriptedModel, get_model

REFUSAL = "I can't find that in the provided documents."

SYSTEM = (
    "You answer questions about company earnings calls. Use only the context. "
    "After each sentence, cite the chunk it came from in square brackets, like [nw-02]. "
    f"If the context does not contain the answer, reply exactly: {REFUSAL}"
)

CITATION = re.compile(r"\[([a-z]{2}-\d{2})\]")


class Retriever(Protocol):
    name: str

    def search(self, query: str, k: int = 5) -> list[str]: ...


@dataclass
class RagOutput:
    answer: str
    retrieved: list[str]


def format_context(chunks: list[Chunk]) -> str:
    return "\n\n".join(f"[{c.id}] {c.doc} / {c.heading}\n{c.text}" for c in chunks)


def build_prompt(question: str, chunks: list[Chunk]) -> str:
    return f"Context:\n{format_context(chunks)}\n\nQuestion: {question}"


def _scripted_generator(questions: dict[str, str]) -> ScriptedModel:
    """Reply from the script, choosing the variant that fits the context."""
    script = json.loads((DATA / "scripted_answers.json").read_text())
    by_question = {text: script[qid] for qid, text in questions.items()}

    def reply(prompt: str, system: str) -> str:
        question = prompt.rsplit("Question: ", 1)[1].strip()
        in_context = set(CITATION.findall(prompt))
        for variant in by_question[question]:
            if set(variant["if"]) <= in_context:
                if not variant["sentences"]:
                    return REFUSAL
                return " ".join(
                    s["text"] + "".join(f" [{c}]" for c in s["cite"]) for s in variant["sentences"]
                )
        return REFUSAL

    return ScriptedModel(reply, name="scripted-generator")


class RagPipeline:
    def __init__(self, retriever: Retriever, chunks: list[Chunk], questions: dict[str, str], k: int = 5):
        self.retriever = retriever
        self.chunks = {c.id: c for c in chunks}
        self.k = k
        self.model = get_model(_scripted_generator(questions))

    def answer(self, question: str) -> RagOutput:
        retrieved = self.retriever.search(question, self.k)
        prompt = build_prompt(question, [self.chunks[i] for i in retrieved])
        return RagOutput(self.model.complete(prompt, system=SYSTEM).text, retrieved)


if __name__ == "__main__":
    from ch09.corpus import load_chunks, load_questions
    from ch09.retrievers import ImprovedRetriever, KeywordRetriever

    chunks, cases = load_chunks(), load_questions()
    question = cases[10].input  # q11, a question whose answer sits in a table
    for retriever in (KeywordRetriever(chunks), ImprovedRetriever(chunks)):
        out = RagPipeline(retriever, chunks, {c.id: c.input for c in cases}).answer(question)
        print(f"{retriever.name}: retrieved {out.retrieved}\n  {out.answer}")
