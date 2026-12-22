"""Load a contract text file and split it into numbered clauses."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from common import estimate_tokens

DATA = Path(__file__).parent / "data"
_SECTION = re.compile(r"^(\d+)\. ([A-Z][A-Z ,-]+)$")
_CLAUSE = re.compile(r"^(\d+\.\d+) (.+)$")


@dataclass(frozen=True)
class Clause:
    id: str  # "5.2", or "preamble" for the opening paragraph
    heading: str  # the section heading, e.g. "Termination"
    text: str

    @property
    def tokens(self) -> int:
        return estimate_tokens(self.text)


@dataclass(frozen=True)
class Contract:
    id: str
    title: str
    clauses: tuple[Clause, ...]

    def clause(self, clause_id: str) -> Clause | None:
        return next((c for c in self.clauses if c.id == clause_id), None)

    @property
    def tokens(self) -> int:
        return sum(c.tokens for c in self.clauses)


def parse_contract(contract_id: str, text: str) -> Contract:
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    title, heading, clauses = lines[0].title(), "Parties", []
    for line in lines[1:]:
        if m := _SECTION.match(line):
            heading = m.group(2).capitalize()
        elif m := _CLAUSE.match(line):
            clauses.append(Clause(m.group(1), heading, m.group(2)))
        elif not clauses:
            clauses.append(Clause("preamble", heading, line))
        else:
            raise ValueError(f"{contract_id}: cannot place line: {line[:60]!r}")
    return Contract(contract_id, title, tuple(clauses))


def load_contract(contract_id: str) -> Contract:
    return parse_contract(contract_id, (DATA / f"{contract_id}.txt").read_text())


def load_all() -> dict[str, Contract]:
    return {p.stem: load_contract(p.stem) for p in sorted(DATA.glob("*.txt"))}


if __name__ == "__main__":
    for contract in load_all().values():
        sections = {c.heading for c in contract.clauses}
        print(f"{contract.id}: {contract.title!r}, {len(contract.clauses)} clauses "
              f"in {len(sections)} sections, about {contract.tokens:,} tokens")
    print(load_contract("msa-harbourline").clause("5.2"))
