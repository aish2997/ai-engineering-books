"""Synthetic questions flatter a keyword retriever.

One question is generated per chunk, so the label comes for free: the chunk
the question was written from is the relevant one. The scripted question
writer does what real models tend to do unless told otherwise: it reuses the
wording of the passage it was shown.
"""

from __future__ import annotations

import re

from ch09.corpus import Chunk, answer_chunks, load_chunks, load_questions
from ch09.eval_retrieval import evaluate, print_table
from ch09.retrievers import ImprovedRetriever, KeywordRetriever
from common import ScriptedModel, get_model
from evalkit import Case

PROMPT = "Write one question that this passage answers.\n\nPassage:\n{passage}"


def _question_from_passage(prompt: str, system: str) -> str:
    passage = prompt.split("Passage:\n", 1)[1]
    first_line = passage.splitlines()[0]
    if "|" in passage:  # a table: ask about its second row using the row label
        label = passage.splitlines()[1].split("|")[0].strip()
        column = first_line.split("|")[1].strip()
        return f"What was {label} in {column}?"
    clause = re.split(r"[.;:]|, ", first_line)[0].strip()
    return f"What are the details behind this statement: {clause}?"


def synthetic_cases(chunks: list[Chunk]) -> list[Case]:
    model = get_model(ScriptedModel(_question_from_passage, name="scripted-question-writer"))
    cases = []
    for chunk in chunks:
        question = model.complete(PROMPT.format(passage=chunk.text)).text
        cases.append(Case(f"syn-{chunk.id}", question, {"relevant": {chunk.id: 2}}, tags=[chunk.kind]))
    return cases


def main() -> None:
    chunks = load_chunks()
    synthetic = synthetic_cases(chunks)
    human = [c for c in load_questions() if answer_chunks(c)]
    for case in synthetic[:3]:
        print(f"{case.id}: {case.input}")
    for label, cases in (("human-written", human), ("synthetic", synthetic)):
        print(f"\n{label} questions ({len(cases)})")
        print_table([evaluate(r.name, r.search, cases) for r in (KeywordRetriever(chunks), ImprovedRetriever(chunks))])


if __name__ == "__main__":
    main()
