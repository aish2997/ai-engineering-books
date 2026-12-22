"""Ingestion: documents in, chunks with stable ids and provenance out.

Each chunk keeps what a citation and an audit need later: the tenant that
owns it, the version of the document it was cut from, a hash of its own text
and its character offsets in that document. Re-ingesting a document only
re-embeds the chunks whose text changed.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

from common import ToyEmbedder, Vector
from ragkit import Chunk, Doc, chunk_doc, load_corpus, searchable

from .tenancy import PUBLIC

DATA = Path(__file__).parent / "data"


def digest(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:12]


def _span(doc: Doc, chunk: Chunk) -> tuple[int, int]:
    """Character offsets of the chunk in its document.

    `chunk_doc` joins whole paragraphs with a space, so the chunk starts where
    its first paragraph starts and ends where its last one ends.
    """
    paragraphs = [p.strip() for p in doc.text.split("\n\n") if p.strip() and p.strip() in chunk.text]
    start = doc.text.find(paragraphs[0])
    end = doc.text.find(paragraphs[-1], start) + len(paragraphs[-1])
    return start, end


class CachedEmbedder:
    """Embeds each distinct text once. `misses` counts the texts actually embedded."""

    def __init__(self, inner: ToyEmbedder | None = None) -> None:
        self.inner = inner or ToyEmbedder()  # an offline stand-in, not a real embedding model
        self.dim = self.inner.dim
        self.cache: dict[str, Vector] = {}
        self.misses = 0

    def embed(self, texts: Sequence[str]) -> list[Vector]:
        out = []
        for text in texts:
            key = digest(text)
            if key not in self.cache:
                self.cache[key] = self.inner.embed([text])[0]
                self.misses += 1
            out.append(self.cache[key])
        return out


@dataclass
class Store:
    """Every chunk by id, and every document by id, for all tenants."""

    chunks: dict[str, Chunk] = field(default_factory=dict)
    docs: dict[str, Doc] = field(default_factory=dict)
    embedder: CachedEmbedder = field(default_factory=CachedEmbedder)

    def ingest(self, doc: Doc, tenant: str) -> dict[str, int]:
        """Add or replace one document. Returns how many chunks were new, changed, unchanged, removed."""
        version = digest(doc.text)
        counts = {"new": 0, "changed": 0, "unchanged": 0, "removed": 0}
        fresh: dict[str, Chunk] = {}
        for chunk in chunk_doc(doc):
            start, end = _span(doc, chunk)
            chunk.meta.update(tenant=tenant, doc_version=version, content_hash=digest(chunk.text), start=start, end=end)
            old = self.chunks.get(chunk.id)
            state = "new" if old is None else "unchanged" if old.meta["content_hash"] == chunk.meta["content_hash"] else "changed"
            counts[state] += 1
            fresh[chunk.id] = chunk
        stale = [cid for cid, c in self.chunks.items() if c.doc_id == doc.id and cid not in fresh]
        for cid in stale:
            del self.chunks[cid]
        counts["removed"] = len(stale)
        self.chunks.update(fresh)
        self.docs[doc.id] = doc
        self.embedder.embed([searchable(c) for c in fresh.values()])  # only new text costs an embedding
        return counts


def load_notes(folder: Path = DATA / "notes") -> list[tuple[Doc, str]]:
    """The tenants' private research notes, each paired with the tenant that owns it."""
    owners = json.loads((DATA / "tenants.json").read_text())
    out = []
    for path in sorted(folder.glob("*.md")):
        text = path.read_text()
        title = text.splitlines()[0].lstrip("# ").strip()
        meta = {"ticker": owners[path.stem]["ticker"], "year": 2025, "quarter": None}
        out.append((Doc(path.stem, title, text, meta), owners[path.stem]["tenant"]))
    return out


def build_store() -> Store:
    """The 20 public reports plus the private notes."""
    store = Store()
    for doc in load_corpus():
        store.ingest(doc, PUBLIC)
    for doc, tenant in load_notes():
        store.ingest(doc, tenant)
    return store
