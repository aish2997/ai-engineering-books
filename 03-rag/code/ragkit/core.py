"""ragkit: the small retrieval kit this book builds in chapters 2 to 7.

The pieces, in the order the book introduces them:

* `Doc` and `Chunk`, and `load_corpus` / `chunk_doc` to get from files to
  pieces small enough to retrieve (chapters 5 and 6);
* `BM25Index`, keyword search (chapter 2);
* `VectorIndex`, search by embedding similarity (chapters 3 and 4);
* `recall_at_k` and `mrr`, to measure whether search found the right thing;
* `build_prompt` and `answer`, which hand the retrieved chunks to a model
  (chapter 7);
* `reader_model`, the offline model: it answers only from the sources it is
  given, so a wrong retrieval visibly produces a wrong answer.

Later chapters add hybrid search, reranking, query rewriting, citations and
more in their own folders without changing this file.
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

from common.embed import _CANON, Embedder, ToyEmbedder, Vector, words
from common.llm import Message, Model, Reply, ScriptedModel, ToolSpec

CORPUS = Path(__file__).parent.parent / "corpus" / "kvartal"

STOPWORDS = set(
    "a an and are as at be by did do does for from had has have how in is it its many much of on or s that the their "
    "to was were what when which who whom whose will with".split()
)


def terms(text: str) -> list[str]:
    """Search terms: lower-case words and numbers, without stopwords."""
    return [w for w in words(text) if w not in STOPWORDS]


# --- documents and chunks ---------------------------------------------------


@dataclass
class Doc:
    id: str
    title: str
    text: str
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass
class Chunk:
    id: str  # "<doc id>#<section slug>-<n>"
    doc_id: str
    title: str  # the document title, kept with every chunk
    section: str
    text: str
    meta: dict[str, Any] = field(default_factory=dict)


def load_corpus(folder: Path = CORPUS) -> list[Doc]:
    """Read every .md report in the folder. The first line is the title."""
    docs = []
    for path in sorted(folder.glob("*.md")):
        text = path.read_text()
        title = text.splitlines()[0].lstrip("# ").strip()
        ticker, year, quarter = path.stem.split("-")
        docs.append(Doc(path.stem, title, text, {"ticker": ticker, "year": int(year), "quarter": quarter}))
    return docs


def load_questions(folder: Path = CORPUS) -> list[dict[str, Any]]:
    return [json.loads(line) for line in (folder / "questions.jsonl").read_text().splitlines() if line.strip()]


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


def chunk_doc(doc: Doc, max_words: int = 120, overlap: int = 0) -> list[Chunk]:
    """Split a Markdown document into chunks.

    Splits at `## ` headings first, so a chunk never straddles two sections,
    then packs whole paragraphs into chunks of at most `max_words` words.
    `overlap` repeats that many words from the end of one chunk at the start
    of the next.
    """
    sections: list[tuple[str, list[str]]] = [("Introduction", [])]
    for block in re.split(r"\n\s*\n", doc.text):
        block = block.strip()
        if not block or block.startswith("# "):
            continue
        if block.startswith("## "):
            sections.append((block[3:].strip(), []))
        else:
            sections[-1][1].append(block)

    chunks: list[Chunk] = []
    for section, paragraphs in sections:
        current: list[str] = []
        pieces: list[str] = []
        for paragraph in paragraphs:
            if current and len(" ".join(current + [paragraph]).split()) > max_words:
                pieces.append(" ".join(current))
                tail = " ".join(current).split()[-overlap:] if overlap else []
                current = [" ".join(tail)] if tail else []
            current.append(paragraph)
        if current:
            pieces.append(" ".join(current))
        for n, piece in enumerate(pieces, start=1):
            chunks.append(Chunk(f"{doc.id}#{_slug(section)}-{n}", doc.id, doc.title, section, piece, dict(doc.meta)))
    return chunks


def chunk_corpus(docs: Sequence[Doc], max_words: int = 120, overlap: int = 0) -> list[Chunk]:
    return [chunk for doc in docs for chunk in chunk_doc(doc, max_words, overlap)]


def searchable(chunk: Chunk) -> str:
    """The text that gets indexed: the document title plus the chunk.

    Without the title, a chunk that says "The gross margin was 38.5 percent"
    cannot be matched to a question that names the company and the quarter.
    """
    return f"{chunk.title}. {chunk.section}. {chunk.text}"


# --- keyword search ---------------------------------------------------------


@dataclass
class Hit:
    chunk: Chunk
    score: float


class BM25Index:
    """Keyword search with BM25 scoring.

    A chunk scores higher when it contains more of the query's terms, when
    those terms are rare in the corpus, and when the chunk is short.
    """

    def __init__(self, chunks: Sequence[Chunk], k1: float = 1.5, b: float = 0.75) -> None:
        self.chunks = list(chunks)
        self.k1, self.b = k1, b
        self.term_counts = [Counter(terms(searchable(c))) for c in self.chunks]
        self.lengths = [sum(tc.values()) for tc in self.term_counts]
        self.avg_length = sum(self.lengths) / max(len(self.lengths), 1)
        self.doc_freq: Counter[str] = Counter()
        for tc in self.term_counts:
            self.doc_freq.update(tc.keys())

    def idf(self, term: str) -> float:
        n, df = len(self.chunks), self.doc_freq.get(term, 0)
        return math.log(1 + (n - df + 0.5) / (df + 0.5))

    def search(self, query: str, k: int = 5) -> list[Hit]:
        query_terms = terms(query)
        hits = []
        for chunk, tc, length in zip(self.chunks, self.term_counts, self.lengths):
            score = 0.0
            for term in query_terms:
                tf = tc.get(term, 0)
                if tf:
                    norm = tf + self.k1 * (1 - self.b + self.b * length / self.avg_length)
                    score += self.idf(term) * tf * (self.k1 + 1) / norm
            if score > 0:
                hits.append(Hit(chunk, score))
        return sorted(hits, key=lambda h: -h.score)[:k]


# --- vector search ----------------------------------------------------------


class VectorIndex:
    """Exact nearest-neighbour search over chunk embeddings.

    Compares the query with every stored vector. That is fine for thousands
    of chunks; chapter 4 covers what to do for millions.
    """

    def __init__(self, chunks: Sequence[Chunk], embedder: Embedder | None = None) -> None:
        self.chunks = list(chunks)
        self.embedder = embedder or ToyEmbedder()
        self.vectors: list[Vector] = self.embedder.embed([searchable(c) for c in self.chunks])

    def search(self, query: str, k: int = 5) -> list[Hit]:
        q = self.embedder.embed([query])[0]
        scored = [Hit(c, sum(x * y for x, y in zip(q, v))) for c, v in zip(self.chunks, self.vectors)]
        return sorted(scored, key=lambda h: -h.score)[:k]


# --- measuring retrieval ----------------------------------------------------


def is_relevant(chunk: Chunk, question: dict[str, Any]) -> bool:
    """A chunk is relevant if it is from the right report and section."""
    return chunk.doc_id == question["doc_id"] and chunk.section == question["section"]


def recall_at_k(hits: Sequence[Hit], question: dict[str, Any], k: int = 5) -> float:
    """1.0 if a relevant chunk is in the top k, else 0.0 (one relevant section per question)."""
    return 1.0 if any(is_relevant(h.chunk, question) for h in hits[:k]) else 0.0


def mrr(hits: Sequence[Hit], question: dict[str, Any]) -> float:
    """Reciprocal rank of the first relevant chunk: 1, 1/2, 1/3, ... or 0."""
    for rank, hit in enumerate(hits, start=1):
        if is_relevant(hit.chunk, question):
            return 1.0 / rank
    return 0.0


# --- generation -------------------------------------------------------------

SYSTEM = (
    "You answer questions about company reports. Use only the sources provided. "
    "After the answer, cite the id of the source you used in square brackets. "
    'If the sources do not contain the answer, reply exactly: I don\'t know.'
)


def build_prompt(question: str, chunks: Sequence[Chunk]) -> str:
    """Sources first, each labelled with its id and title; the question last."""
    parts = []
    for chunk in chunks:
        parts.append(f'<source id="{chunk.id}" title="{chunk.title}">\n{chunk.text}\n</source>')
    parts.append(f"Question: {question}")
    return "\n\n".join(parts)


@dataclass
class Answer:
    question: str
    text: str
    chunks: list[Chunk]
    reply: Reply

    @property
    def cited(self) -> list[str]:
        return re.findall(r"\[([^\[\]]+)\]", self.text)


def answer(model: Model, question: str, hits: Sequence[Hit]) -> Answer:
    chunks = [h.chunk for h in hits]
    reply = model.complete(build_prompt(question, chunks), system=SYSTEM)
    return Answer(question, reply.text, chunks, reply)


# --- the offline model ------------------------------------------------------

_SOURCE = re.compile(r'<source id="([^"]+)" title="([^"]*)">\n(.*?)\n</source>', re.S)
_SENTENCE = re.compile(r"(?<=[.!?])\s+(?=[A-Z])")


def _concepts(text: str) -> set[str]:
    """Terms as the reader compares them: synonyms merged, plural "s" dropped.

    The reader is allowed to understand a little more than keyword search
    does, because a real model does.
    """
    out = set()
    for term in terms(text):
        term = _CANON.get(term, term)
        out.add(term[:-1] if len(term) > 4 and term.endswith("s") else term)
    return out


_NUMBER = re.compile(r"\d|\b(?:one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|twenty)\b", re.I)
_WANTS_NUMBER = re.compile(r"\bhow (?:much|many|long|far|large|big)\b|\bwhat (?:was|is|does|did)\b.*\b(?:cost|margin|capacity|value|payout|price)\b|\bwhen\b", re.I)
_NAME = re.compile(r"\b[A-Z][a-zà-ÿ]+ [A-Z][a-zà-ÿ]+")


def reader_model(min_score: float = 2.0, hallucinate: bool = False, name: str = "reader") -> ScriptedModel:
    """An offline model that answers from the sources in the prompt.

    It picks one sentence from the sources and returns it with the source's
    id. A sentence scores a point for each term it shares with the question
    (a few synonyms count as the same word), half a point for each question
    term in its source's title (so "Nordholm" and "third quarter" pull
    towards the right report), and a point if it holds the kind of thing
    the question asks for: a number for "how much", a name for "who".

    If no sentence reaches `min_score` it says it does not know, or, with
    `hallucinate=True`, makes something up, which is what a model without
    grounding instructions tends to do.

    It has no knowledge of its own, so if retrieval hands it the wrong
    chunk it gives a confident wrong answer with a citation. A real model
    reads far better than this, and fails in the same way.
    """

    def policy(messages: Sequence[Message], system: str, tools: Sequence[ToolSpec]) -> str:
        prompt = str(messages[-1]["content"])
        question = prompt.rsplit("Question:", 1)[-1]
        q_terms = _concepts(question)
        wants_number = bool(_WANTS_NUMBER.search(question))
        wants_name = bool(re.search(r"\bwho\b", question, re.I))
        best: tuple[float, str, str] = (0.0, "", "")
        for source_id, title, body in _SOURCE.findall(prompt):
            title_terms = _concepts(title)
            for sentence in _SENTENCE.split(body.replace("\n", " ")):
                shared = len(q_terms & _concepts(sentence))
                if not shared:
                    continue
                score = shared + 0.5 * len(q_terms & title_terms)
                if wants_number and _NUMBER.search(sentence):
                    score += 1.0
                if wants_name and _NAME.search(sentence):
                    score += 1.0
                if score >= min_score and score > best[0]:
                    best = (score, sentence.strip(), source_id)
        if best[1]:
            return f"{best[1]} [{best[2]}]"
        if hallucinate:
            return "It was approximately 12 percent, in line with the previous year."
        return "I don't know."

    return ScriptedModel(policy, name=name)
