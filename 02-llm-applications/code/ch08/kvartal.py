"""Kvartal's question-answering prompt, as blocks for the cache simulator."""

from __future__ import annotations

from ch08.cache_sim import Block

INSTRUCTIONS_TOKENS = 600
FILING_TOKENS = 30_000
QUESTION_TOKENS = 40
ANSWER_TOKENS = 350

QUESTIONS = [
    "What was total revenue for the quarter?",
    "How did gross margin change from the prior quarter?",
    "What guidance did management give for next quarter?",
    "Which segment grew fastest year over year?",
    "How much cash and equivalents does the company hold?",
    "What did the CFO say about operating expenses?",
    "Were there any one-off charges this quarter?",
    "What risks did management highlight on the call?",
]


def instructions(cache: str = "") -> Block:
    return Block("Kvartal analyst instructions v12", INSTRUCTIONS_TOKENS, cache)


def filing(name: str = "NORTHWIND 10-Q 2026-Q3", cache: str = "") -> Block:
    return Block(f"<filing>{name}</filing>", FILING_TOKENS, cache)


def question(text: str, prefix: str = "") -> Block:
    return Block(prefix + text, QUESTION_TOKENS)


def clock(seconds: float) -> str:
    """A wall-clock timestamp for a request `seconds` after 09:00:00."""
    s = int(seconds)
    return f"Current time: 2026-12-01T{9 + s // 3600:02d}:{s % 3600 // 60:02d}:{s % 60:02d}Z"
