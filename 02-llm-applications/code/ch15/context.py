"""Build what the model sees: a stable prefix, then the part that changes.

The system prompt holds the contract (all of it, or only the parties and
definitions when the contract is too long to send whole). It is identical
for every request about that contract, so a provider can cache it. The user
message holds what varies: the clauses selected for this question, the task
instructions and the question.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass

from common import estimate_tokens

from . import prompts
from .contract import Clause, Contract

FULL_CONTEXT_LIMIT = 6_000  # tokens; longer contracts are sent as selected clauses
SELECT_TOP_K = 4
SELECT_BUDGET = 1_200  # tokens of selected clauses per question
_STOP = set("a an and any are as at be by can do does for from has have how if in is it its many much "
            "must need needed not of on or our that the their this to under we what when where which "
            "who will with within".split())
_REFERENCE = re.compile(r"clauses? (\d+\.\d+)(?: (?:and|or) (?:clause )?(\d+\.\d+))?")


@dataclass(frozen=True)
class Context:
    mode: str  # "full" or "selected"
    system: str  # the cacheable prefix
    selected: str  # labelled clauses for the user message; empty in full mode
    clauses: tuple[Clause, ...]  # every clause the model can see, for verification

    @property
    def tokens(self) -> int:
        return estimate_tokens(self.system + self.selected)


def render(clauses: tuple[Clause, ...] | list[Clause]) -> str:
    return "\n".join(f'<clause id="{c.id}" heading="{c.heading}">{c.text}</clause>' for c in clauses)


def _words(text: str) -> set[str]:
    words = re.findall(r"[a-z]+", text.lower())
    return {w[:6] for w in words if w not in _STOP and len(w) > 2}  # crude stem: "terminate", "termination"


def always_included(contract: Contract) -> tuple[Clause, ...]:
    """The parties and the definitions: nearly every question depends on them."""
    return tuple(c for c in contract.clauses if c.id == "preamble" or c.heading == "Definitions")


def select_clauses(contract: Contract, question: str, top_k: int = SELECT_TOP_K,
                   follow_references: bool = True, budget: int = SELECT_BUDGET) -> list[Clause]:
    """Rank clauses by words shared with the question; add the clauses they point to.

    A shared word counts for more when few clauses contain it, so "Customer",
    which is in half the contract, counts for little. A heading word counts double.
    """
    fixed = {c.id for c in always_included(contract)}
    q = _words(question)
    in_clauses = Counter(w for c in contract.clauses for w in _words(c.heading + " " + c.text))
    scored = []
    for position, clause in enumerate(contract.clauses):
        if clause.id in fixed:
            continue
        score = sum((2 if w in _words(clause.heading) else 1) / in_clauses[w]
                    for w in q & _words(clause.heading + " " + clause.text))
        if score:
            scored.append((-score, position, clause))
    chosen = [clause for _, _, clause in sorted(scored)[:top_k]]
    if follow_references:  # "Subject to clause 5.3" means 5.3 is part of the answer
        for clause in list(chosen):
            for ref in (r for match in _REFERENCE.findall(clause.text) for r in match if r):
                target = contract.clause(ref)
                if target and target not in chosen and target.id not in fixed:
                    chosen.append(target)
    kept, used = [], 0
    for clause in chosen:  # best first, until the budget is spent
        if used + clause.tokens <= budget:
            kept.append(clause)
            used += clause.tokens
    return sorted(kept, key=contract.clauses.index)  # document order reads better


def build_context(contract: Contract, question: str | None = None, mode: str = "auto",
                  follow_references: bool = True) -> Context:
    """`question=None` is for extraction, which always needs the whole contract."""
    if mode == "auto":
        mode = "full" if question is None or contract.tokens <= FULL_CONTEXT_LIMIT else "selected"
    system_prompt = prompts.load("system", "v1")
    if mode == "full":
        system = system_prompt.render(contract_id=contract.id, title=contract.title, clauses=render(contract.clauses))
        return Context("full", system, "", contract.clauses)
    fixed = always_included(contract)
    picked = select_clauses(contract, question or "", follow_references=follow_references)
    system = system_prompt.render(contract_id=contract.id, title=contract.title, clauses=render(fixed))
    selected = f"<selected_clauses>\n{render(picked)}\n</selected_clauses>\n"
    return Context("selected", system, selected, fixed + tuple(picked))


if __name__ == "__main__":
    from .contract import load_contract

    msa = load_contract("msa-harbourline")
    for question in ["Can the Customer terminate for convenience, and what does it cost?",
                     "Can the price go up?"]:
        picked = select_clauses(msa, question)
        print(f"Q: {question}\n   selected: {[c.id for c in picked]}")
    full = build_context(msa, "Can the price go up?", mode="full")
    sel = build_context(msa, "Can the Customer terminate for convenience, and what does it cost?", mode="selected")
    other = build_context(msa, "Can the price go up?", mode="selected")
    print(f"\nfull mode:     prefix {estimate_tokens(full.system):>5} tokens, selected clauses {estimate_tokens(full.selected):>4}")
    print(f"selected mode: prefix {estimate_tokens(sel.system):>5} tokens, selected clauses {estimate_tokens(sel.selected):>4}")
    print(f"prefix identical for two different questions: {sel.system == other.system}")
    print(f"\n{sel.selected}")
