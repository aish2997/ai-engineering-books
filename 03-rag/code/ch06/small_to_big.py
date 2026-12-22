"""Search small, return large: parent-child and sentence-window retrieval.

Both index single sentences, because a sentence matches a question more
precisely than a whole section does. They differ in what they hand to the
reader:

* parent-child returns the whole section (the parent) each matching
  sentence came from;
* sentence-window returns the sentence with its neighbours on each side.
"""

from __future__ import annotations

from typing import Callable, Sequence

from ragkit import Chunk, Doc, Hit, chunk_doc

from ch06.kit import KeywordIndex
from ch06.splitters import sentence_chunks

Index = Callable[[Sequence[Chunk]], object]


def parent_child_search(docs: Sequence[Doc], make_index: Index = KeywordIndex, k: int = 5, fetch: int = 20):
    """Returns (number of indexed sentences, search function)."""
    parents = {c.id: c for doc in docs for c in chunk_doc(doc, max_words=10_000)}
    children = [c for doc in docs for c in sentence_chunks(doc)]
    index = make_index(children)

    def search(query: str) -> list[Hit]:
        hits: list[Hit] = []
        seen: set[str] = set()
        for hit in index.search(query, k=fetch):  # several sentences may share a parent, so fetch more than k
            parent_id = hit.chunk.meta["parent"]
            if parent_id not in seen:
                seen.add(parent_id)
                hits.append(Hit(parents[parent_id], hit.score))
        return hits[:k]

    return len(children), search


def sentence_window_search(docs: Sequence[Doc], make_index: Index = KeywordIndex, k: int = 5, window: int = 1):
    """Returns (number of indexed sentences, search function)."""
    children = [c for doc in docs for c in sentence_chunks(doc)]
    by_place = {(c.meta["parent"], c.meta["position"]): c for c in children}
    index = make_index(children)

    def search(query: str) -> list[Hit]:
        hits = []
        for hit in index.search(query, k=k):
            parent, position = hit.chunk.meta["parent"], hit.chunk.meta["position"]
            around = [by_place[(parent, p)] for p in range(position - window, position + window + 1) if (parent, p) in by_place]
            text = " ".join(c.text for c in around)
            hits.append(Hit(Chunk(hit.chunk.id, hit.chunk.doc_id, hit.chunk.title, hit.chunk.section, text, hit.chunk.meta), hit.score))
        return hits

    return len(children), search
