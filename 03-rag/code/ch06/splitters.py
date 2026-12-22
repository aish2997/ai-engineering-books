"""Chunking strategies, from the crudest to the shared `chunk_doc`.

Every function takes a `Doc` and returns `Chunk`s, so each can be dropped
into the same index and the same evaluation.
"""

from __future__ import annotations

import re
from typing import Sequence

from ragkit import Chunk, Doc, chunk_doc
from ragkit.core import _slug

_SENTENCE = re.compile(r"(?<=[.!?])\s+(?=[A-Z])")


# --- step 1 and 2: fixed-size windows, then overlap ---------------------------


def fixed_chunks(doc: Doc, size: int = 60, overlap: int = 0) -> list[Chunk]:
    """Cut the raw text every `size` words, wherever that falls.

    With `overlap`, each chunk starts `overlap` words before the previous one ended.
    """
    tokens = doc.text.split()
    step = size - overlap
    chunks = []
    for n, start in enumerate(range(0, len(tokens), step), start=1):
        piece = " ".join(tokens[start:start + size])
        chunks.append(Chunk(f"{doc.id}#{n}", doc.id, doc.title, "", piece, dict(doc.meta)))
        if start + size >= len(tokens):
            break
    return chunks


# --- step 3: split where the author did ---------------------------------------


def sections_of(doc: Doc) -> list[tuple[str, list[str]]]:
    """(heading, paragraphs) for each `## ` section; text before the first heading is "Introduction"."""
    sections: list[tuple[str, list[str]]] = [("Introduction", [])]
    for block in re.split(r"\n\s*\n", doc.text):
        block = block.strip()
        if not block or block.startswith("# "):
            continue
        if block.startswith("## "):
            sections.append((block[3:].strip(), []))
        else:
            sections[-1][1].append(block)
    return sections


def section_chunks(doc: Doc) -> list[Chunk]:
    """One chunk per section, however long the section is."""
    return [
        Chunk(f"{doc.id}#{_slug(section)}-1", doc.id, doc.title, section, " ".join(paragraphs), dict(doc.meta))
        for section, paragraphs in sections_of(doc)
    ]


# --- recursive splitting: go one level finer only when a piece is too big ------


def _pack(pieces: Sequence[str], max_words: int) -> list[str]:
    """Join consecutive pieces into groups of at most `max_words` words."""
    groups: list[str] = []
    current: list[str] = []
    for piece in pieces:
        if current and len(" ".join(current + [piece]).split()) > max_words:
            groups.append(" ".join(current))
            current = []
        current.append(piece)
    if current:
        groups.append(" ".join(current))
    return groups


def split_recursive(text: str, max_words: int, level: int = 0) -> list[str]:
    """Split by paragraph, then sentence, then word, going finer only where a piece is still too long."""
    if len(text.split()) <= max_words:
        return [text.strip()]
    if level == 0:
        pieces = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    elif level == 1:
        pieces = _SENTENCE.split(text.strip())
    else:
        tokens = text.split()
        return [" ".join(tokens[i:i + max_words]) for i in range(0, len(tokens), max_words)]
    small: list[str] = []
    for piece in pieces:
        small += split_recursive(piece, max_words, level + 1) if len(piece.split()) > max_words else [piece]
    return _pack(small, max_words)


def recursive_chunks(doc: Doc, max_words: int = 120) -> list[Chunk]:
    """Sections first, then `split_recursive` inside each section."""
    chunks = []
    for section, paragraphs in sections_of(doc):
        for n, piece in enumerate(split_recursive("\n\n".join(paragraphs), max_words), start=1):
            chunks.append(Chunk(f"{doc.id}#{_slug(section)}-{n}", doc.id, doc.title, section, piece, dict(doc.meta)))
    return chunks


# --- small units for parent-child and sentence-window retrieval ---------------


def sentence_chunks(doc: Doc) -> list[Chunk]:
    """One chunk per sentence. `meta` records the parent section chunk and the sentence's position."""
    chunks = []
    for parent in chunk_doc(doc, max_words=10_000):  # one chunk per section
        for n, sentence in enumerate(_SENTENCE.split(parent.text)):
            meta = {**doc.meta, "parent": parent.id, "position": n}
            chunks.append(Chunk(f"{parent.id}/s{n + 1}", doc.id, doc.title, parent.section, sentence.strip(), meta))
    return chunks
