"""Ways to build the context for one question about the contract.

Each builder returns `(system, prompt)`. The system prompt never changes
between questions; the prompt is the user message.
"""

from __future__ import annotations

import math
import re
from collections import Counter

from .contract import TITLE, Clause

SYSTEM = (
    "You are Lexa, a contract assistant used by lawyers. Answer the question using only "
    "the contract text you are given. Give the clause number for every statement."
)
QUOTE_FIRST = (
    "First copy the passages that answer the question, word for word, inside <quotes> tags, "
    "each with its clause number. Then write the answer inside <answer> tags, using only those passages."
)
ABSTAIN = "If the text you were given does not answer the question, reply exactly: NOT IN CONTEXT"


# --- layouts for the whole contract --------------------------------------------


def question_first(contract: str, question: str) -> tuple[str, str]:
    """The naive layout: question on top, then the whole contract."""
    return SYSTEM, f"Question: {question}\n\nContract:\n{contract}"


def documents_first(contract: str, question: str, quote_first: bool = False) -> tuple[str, str]:
    """The whole contract first, the question after it."""
    ask = f"{QUOTE_FIRST}\n\n" if quote_first else ""
    return SYSTEM, f'<contract title="{TITLE}">\n{contract}\n</contract>\n\n{ask}Question: {question}'


# --- selecting --------------------------------------------------------------------

STOPWORDS = set(
    "a an and any are as at be by can do does for from has have how if in is it its long may "
    "much must no not of on or that the there this to what when where which who will with would".split()
)


def words(text: str) -> list[str]:
    """Lower-case words with a crude plural strip, minus stopwords."""
    found = re.findall(r"[a-z]+", text.lower())
    return [w[:-1] if w.endswith("s") and len(w) > 3 else w for w in found if w not in STOPWORDS]


def select_clauses(clauses: list[Clause], question: str, k: int = 3) -> list[Clause]:
    """The k clauses that share the most informative words with the question.

    A word counts for more when few clauses contain it, and double when it is
    in the clause's title. Selected clauses come back in contract order.
    """
    bags = {c.number: Counter(words(c.title + " " + c.text)) for c in clauses}
    titles = {c.number: set(words(c.title)) for c in clauses}
    n = len(clauses)

    def weight(word: str) -> float:
        containing = sum(1 for bag in bags.values() if word in bag)
        return math.log(n / containing) if containing else 0.0

    def score(c: Clause) -> float:
        return sum(
            weight(w) * (2 if w in titles[c.number] else 1)
            for w in set(words(question))
            if w in bags[c.number]
        )

    best = sorted(clauses, key=lambda c: (-score(c), c.number))[:k]
    return sorted(best, key=lambda c: c.number)


# --- structuring -------------------------------------------------------------------


def render(clauses: list[Clause]) -> str:
    """Labelled clauses: each one carries its number and title, the contract its name."""
    parts = [f'<contract title="{TITLE}">']
    for c in clauses:
        parts.append(f'<clause number="{c.number}" title="{c.title}">\n{c.text}\n</clause>')
    parts.append("</contract>")
    return "\n".join(parts)


def selected(clauses: list[Clause], question: str, k: int = 3) -> tuple[str, str]:
    """Only the relevant clauses, labelled, with quote-first and an abstain rule."""
    chosen = select_clauses(clauses, question, k)
    return SYSTEM, f"{render(chosen)}\n\n{QUOTE_FIRST}\n{ABSTAIN}\n\nQuestion: {question}"


# --- compressing -------------------------------------------------------------------


def outline(clauses: list[Clause]) -> str:
    """A map of the contract: each clause's number, title and first sentence."""
    lines = []
    for c in clauses:
        first = re.sub(r"^\d+\.\d+ ", "", c.text.split("\n")[0])
        first = re.split(r"(?<=[a-z\)])\. ", first)[0].rstrip(".")
        lines.append(f"{c.number}. {c.title}: {first}.")
    return "\n".join(lines)
