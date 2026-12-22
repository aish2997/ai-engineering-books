"""Checks that code can make against the source text. No model involved."""

from __future__ import annotations

import re

MIN_QUOTE_CHARS = 15  # a three-word "quote" proves nothing
_NUMBER = re.compile(r"\d[\d,]*(?:\.\d+)?")
_MARKER = re.compile(r"\[([^\]\s]+)\]")
_QUOTE_MARKS = str.maketrans({"‘": "'", "’": "'", "“": '"', "”": '"'})


def normalise(text: str) -> str:
    """Remove differences that do not change the words: case, spacing, curly quotes."""
    return " ".join(text.translate(_QUOTE_MARKS).casefold().split())


def quote_in(quote: str, source: str) -> bool:
    """Is `quote` a word-for-word passage of `source`?"""
    q = normalise(quote)
    return len(q) >= MIN_QUOTE_CHARS and q in normalise(source)


def numbers(text: str) -> set[str]:
    """Every number in the text, without thousands separators: {'120', '1000000'}."""
    return {m.group().replace(",", "").rstrip(".") for m in _NUMBER.finditer(text)}


def markers(text: str) -> list[str]:
    """Clause ids cited in an answer as [5.2]."""
    return _MARKER.findall(text)


def strip_markers(text: str) -> str:
    return _MARKER.sub("", text)
