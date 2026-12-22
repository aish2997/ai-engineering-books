"""Contextual retrieval: a generated one-line context for every chunk.

Run from the code/ folder:  python -m ch06.context

For each chunk, a model is shown the whole document and the chunk, and
writes one sentence saying where the chunk comes from. That sentence is
indexed together with the chunk. The chunk text handed to the reader is
unchanged.

Offline, the sentence comes from a scripted model that reads the title
line and the nearest heading above the chunk. A real model writes a freer
sentence and is sometimes wrong; the cost structure is the same: one model
call per chunk, with the whole document in each prompt.
"""

from __future__ import annotations

import re
from typing import Sequence

from common import get_model
from common.llm import Message, Model, ScriptedModel, ToolSpec
from ragkit import Chunk, Doc, chunk_doc, load_corpus

PROMPT = """<document>
{document}
</document>

Here is a chunk from that document:

<chunk>
{chunk}
</chunk>

Write one sentence that says where this chunk sits in the document (company, period, section), so that a search engine can find the chunk. Reply with the sentence only."""

_SHORT = {"first": "Q1", "second": "Q2", "third": "Q3", "fourth": "Q4"}


def scripted_contextualizer() -> ScriptedModel:
    def policy(messages: Sequence[Message], system: str, tools: Sequence[ToolSpec]) -> str:
        prompt = str(messages[-1]["content"])
        document = prompt.split("<document>\n", 1)[1].split("\n</document>", 1)[0]
        chunk = prompt.split("<chunk>\n", 1)[1].split("\n</chunk>", 1)[0]
        title = document.splitlines()[0].lstrip("# ")
        company, _, rest = title.partition(":")
        period = re.search(r"(first|second|third|fourth) quarter (\d{4})", rest)
        # The section is the nearest heading above the place where the chunk starts.
        start = " ".join(document.split()).find(" ".join(chunk.split())[:40])
        before = document[: _raw_offset(document, start)]
        names = re.findall(r"^## (.+)$", before, flags=re.M)
        section = names[-1] if names else "opening"
        when = f"{_SHORT[period.group(1)]} {period.group(2)} (the {period.group(1)} quarter of {period.group(2)})" if period else "an unknown period"
        return f"This passage is from the {section} section of {company.strip()}'s interim report for {when}."

    return ScriptedModel(policy, name="contextualizer")


def _raw_offset(document: str, flat_offset: int) -> int:
    """Map an offset in the whitespace-collapsed document back to the raw document."""
    if flat_offset <= 0:
        return 0
    seen = 0
    previous_space = True
    for i, ch in enumerate(document):
        if ch.isspace():
            if not previous_space:
                seen += 1
            previous_space = True
        else:
            seen += 1
            previous_space = False
        if seen > flat_offset:
            return i + 1
    return len(document)


def add_context(docs: Sequence[Doc], chunks: Sequence[Chunk], model: Model) -> tuple[dict[str, str], int]:
    """One model call per chunk. Returns {chunk id: context sentence} and the input tokens spent."""
    by_id = {doc.id: doc for doc in docs}
    contexts: dict[str, str] = {}
    tokens = 0
    for chunk in chunks:
        reply = model.complete(PROMPT.format(document=by_id[chunk.doc_id].text.strip(), chunk=chunk.text))
        contexts[chunk.id] = reply.text.strip()
        tokens += reply.input_tokens
    return contexts, tokens


if __name__ == "__main__":
    docs = load_corpus()
    doc = next(d for d in docs if d.id == "NORD-2025-Q3")
    chunks = chunk_doc(doc)
    contexts, tokens = add_context(docs, chunks, get_model(scripted_contextualizer()))
    chunk = chunks[3]
    print("chunk id:", chunk.id)
    print("chunk:   ", chunk.text[:88], "...")
    print("context: ", contexts[chunk.id])
    print(f"\n{len(chunks)} chunks in this report -> {len(chunks)} model calls, {tokens:,} input tokens")
    print(f"whole corpus at this rate: {len(docs) * len(chunks)} calls, about {len(docs) * tokens:,} input tokens")
