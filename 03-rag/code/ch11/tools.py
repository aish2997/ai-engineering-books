"""The two tools the search agent may call: `search` and `open_report`.

`search` returns short results (one matching sentence per hit) so that many
searches fit in the context window; `open_report` returns a whole report when
the agent decides it needs to read one.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Sequence

from common import ToolSpec
from ragkit import BM25Index, Doc, chunk_corpus, load_corpus, terms

DATA = Path(__file__).parent / "data"
TICKERS = ["NORD", "VNTR", "SOLV", "BREN", "KALD"]
QUARTERS = ["Q1", "Q2", "Q3", "Q4"]
MAX_RESULTS = 10

SEARCH_SPEC: ToolSpec = {
    "name": "search",
    "description": (
        "Keyword search over passages of the 2025 interim reports. Returns up to `k` passages, best first, "
        "each with the report id, the section and the sentence that matches best. Use `company` and `quarter` "
        "to restrict the search instead of putting them in the query. Call `open_report` to read a full report."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "Words likely to appear in the passage, e.g. 'operating margin'."},
            "company": {"type": "string", "enum": TICKERS, "description": "Ticker: NORD Nordholm, VNTR Vintra, SOLV Solvik, BREN Brenna, KALD Kaldera."},
            "quarter": {"type": "string", "enum": QUARTERS},
            "k": {"type": "integer", "minimum": 1, "maximum": MAX_RESULTS, "default": 5},
        },
        "required": ["query"],
    },
}

OPEN_SPEC: ToolSpec = {
    "name": "open_report",
    "description": "Return the full text of one report, by the `doc_id` a search result gave you (e.g. 'NORD-2025-Q3').",
    "input_schema": {"type": "object", "properties": {"doc_id": {"type": "string"}}, "required": ["doc_id"]},
}

TOOL_SPECS = [SEARCH_SPEC, OPEN_SPEC]

_SENTENCE = re.compile(r"(?<=[.!?])\s+(?=[A-Z])")


def best_sentence(text: str, query: str, limit: int = 240) -> str:
    """The sentence sharing most terms with the query: what a search engine calls a highlight."""
    wanted = set(terms(query))
    sentences = _SENTENCE.split(text)
    best = max(sentences, key=lambda s: len(wanted & set(terms(s))))
    return best if len(best) <= limit else best[: limit - 3] + "..."


def load_extra(folder: Path = DATA) -> list[Doc]:
    """Documents that are not company reports: third-party notes uploaded to Kvartal."""
    docs = []
    for path in sorted(folder.glob("*.md")):
        text = path.read_text()
        ticker = path.stem.split("-")[0]
        docs.append(Doc(path.stem, text.splitlines()[0].lstrip("# ").strip(), text, {"ticker": ticker, "year": 2025, "quarter": "", "untrusted": True}))
    return docs


class Library:
    """The corpus behind the tools. `run` executes one tool call and returns a string."""

    def __init__(self, docs: Sequence[Doc] | None = None) -> None:
        self.docs = {d.id: d for d in (docs if docs is not None else load_corpus())}
        self.chunks = chunk_corpus(list(self.docs.values()))

    def search(self, query: str, company: str = "", quarter: str = "", k: int = 5) -> str:
        if company and company not in TICKERS:
            raise ValueError(f"unknown company {company!r}; use one of {TICKERS}")
        if quarter and quarter not in QUARTERS:
            raise ValueError(f"unknown quarter {quarter!r}; use one of {QUARTERS}")
        # Filter first, then rank: the filter is exact, so it belongs in code, not in the query text.
        pool = [c for c in self.chunks
                if (not company or c.meta["ticker"] == company) and (not quarter or c.meta["quarter"] == quarter)]
        hits = BM25Index(pool).search(query, k=min(int(k), MAX_RESULTS))
        results = [{"doc_id": h.chunk.doc_id, "section": h.chunk.section, "title": h.chunk.title,
                    "text": best_sentence(h.chunk.text, query)} for h in hits]
        return json.dumps(results, ensure_ascii=False)

    def open_report(self, doc_id: str) -> str:
        if doc_id not in self.docs:
            raise ValueError(f"no report with id {doc_id!r}")
        return self.docs[doc_id].text

    def run(self, name: str, args: dict[str, Any]) -> str:
        if name == "search":
            return self.search(**args)
        if name == "open_report":
            return self.open_report(**args)
        raise ValueError(f"unknown tool {name!r}")
