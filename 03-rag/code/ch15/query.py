"""Query understanding: rewrite a follow-up, extract filters, choose a route.

Each step is one small model call. Offline the three models are scripted;
`get_model` swaps in a real one when AIBOOK_LIVE=1. Whatever a model returns
is validated here before anything else uses it.
"""

from __future__ import annotations

import json
import re
from typing import Sequence

from pydantic import BaseModel, ValidationError

from common import Message, Model, Reply, ScriptedModel, ToolSpec

from .retrieve import Filters

COMPANIES = {"nordholm": "NORD", "vintra": "VNTR", "solvik": "SOLV", "brenna": "BREN", "kaldera": "KALD"}
ORDINAL = {"first": "Q1", "second": "Q2", "third": "Q3", "fourth": "Q4"}
QUARTER_NAME = {v: k for k, v in ORDINAL.items()}

# --- 1. rewriting a follow-up into a standalone question ---------------------

REWRITE_SYSTEM = (
    "Rewrite the user's latest message as one standalone question that can be understood without the "
    "conversation. Resolve pronouns and relative periods. If it is already standalone, return it unchanged. "
    "Return only the question."
)

TEMPLATES = {
    "margin": "What was {name}'s gross margin in the {qname} quarter of {year}?",
    "sales": "How much did {name} sell in {quarter} {year}?",
    "staff": "How many employees did {name} have at the end of the {qname} quarter of {year}?",
}


def _company(text: str) -> str | None:
    return next((name for name in COMPANIES if name in text.lower()), None)


def _period(text: str) -> tuple[str | None, int | None]:
    year = re.search(r"\b(20\d\d)\b", text)
    quarter = re.search(r"\bQ([1-4])\b", text)
    named = re.search(r"\b(first|second|third|fourth) quarter", text, re.I)
    q = f"Q{quarter.group(1)}" if quarter else ORDINAL[named.group(1).lower()] if named else None
    if q is None and re.search(r"\bend of 20\d\d", text):
        q = "Q4"
    return q, int(year.group(1)) if year else None


def _metric(text: str) -> str | None:
    low = text.lower()
    if "margin" in low:
        return "margin"
    if re.search(r"\b(sell|sold|sales|revenue|turnover)\b", low):
        return "sales"
    if re.search(r"\b(employ|employees|workforce|people|staff)\b", low):
        return "staff"
    return None


def rewriter_model() -> ScriptedModel:
    """Plays a small model that rewrites follow-ups.

    Deliberate flaw: it resolves "it" and "its" to the FIRST company in the
    conversation, not the most recent one.
    """

    def policy(messages: Sequence[Message], system: str, tools: Sequence[ToolSpec]) -> str:
        *history, latest = [str(m["content"]) for m in messages if m["role"] == "user"]
        if _company(latest) and _metric(latest):
            return latest
        previous = history[-1]
        name = _company(latest) or _company(previous)
        if re.search(r"\b(it|its)\b", latest, re.I):
            name = _company(history[0])  # the flaw
        quarter, year = _period(previous)
        if re.search(r"quarter (before|earlier)|previous quarter", latest, re.I) and quarter:
            n = int(quarter[1]) - 1
            quarter, year = (f"Q{n}", year) if n else ("Q4", (year or 2025) - 1)
        metric = _metric(latest) or _metric(previous)
        if not (name and quarter and year and metric):
            return latest
        return TEMPLATES[metric].format(name=name.capitalize(), quarter=quarter, qname=QUARTER_NAME[quarter], year=year)

    return ScriptedModel(policy, name="rewriter")


def rewrite(model: Model, question: str, history: Sequence[str]) -> tuple[str, Reply | None]:
    """`history` holds the earlier standalone questions. No history, no model call."""
    if not history:
        return question, None
    reply = model.chat([{"role": "user", "content": h} for h in history] + [{"role": "user", "content": question}],
                       system=REWRITE_SYSTEM)
    return reply.text.strip() or question, reply


# --- 2. extracting metadata filters ------------------------------------------

EXTRACT_SYSTEM = (
    "Extract search filters from the question as JSON with the keys company, year and quarter. "
    "Use null for anything the question does not state."
)


class Extracted(BaseModel):
    company: str | None = None
    year: int | None = None
    quarter: str | None = None


def extractor_model() -> ScriptedModel:
    """Plays a small model that reads filters out of a question.

    Deliberate flaw: it takes any year in the question as the report's year,
    including the year an event will happen in.
    """

    def policy(messages: Sequence[Message], system: str, tools: Sequence[ToolSpec]) -> str:
        question = str(messages[-1]["content"])
        quarter, year = _period(question)
        return json.dumps({"company": _company(question), "year": year, "quarter": quarter})

    return ScriptedModel(policy, name="extractor")


def extract_filters(model: Model, question: str) -> tuple[Filters, Reply]:
    """Ask for filters, then keep only values that are valid for this corpus."""
    reply = model.complete(question, system=EXTRACT_SYSTEM)
    try:
        raw = Extracted.model_validate_json(reply.text)
    except ValidationError:
        return Filters(), reply  # a malformed reply means no filter, not a crash
    ticker = COMPANIES.get((raw.company or "").lower())
    quarter = raw.quarter if raw.quarter in QUARTER_NAME else None
    year = raw.year if raw.year and 1990 <= raw.year <= 2100 else None
    return Filters(ticker=ticker, year=year, quarter=quarter), reply


# --- 3. routing ---------------------------------------------------------------

ROUTE_SYSTEM = (
    "Decide how to answer the question. Reply 'sql' if the answer must be computed over several quarters or "
    "companies (a total, an average, a ranking, a trend). Otherwise reply 'text'."
)

_COMPUTED = re.compile(r"\b(average|total|combined|highest|lowest|most|least|peak|rank|sum|across)\b", re.I)


def router_model() -> ScriptedModel:
    """Plays a small model that picks a route. It goes by surface words, so it over-routes to SQL."""

    def policy(messages: Sequence[Message], system: str, tools: Sequence[ToolSpec]) -> str:
        return "sql" if _COMPUTED.search(str(messages[-1]["content"])) else "text"

    return ScriptedModel(policy, name="router")


def route(model: Model, question: str) -> tuple[str, Reply]:
    reply = model.complete(question, system=ROUTE_SYSTEM)
    choice = reply.text.strip().lower()
    return (choice if choice in ("sql", "text") else "text"), reply
