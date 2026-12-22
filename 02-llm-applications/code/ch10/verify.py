"""Checks that need no model: is each quote really in the source, and do the
numbers and names in the answer come from it?

Run the small demo from code/: python -m ch10.verify
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

DATA = Path(__file__).parent / "data"
MIN_QUOTE_WORDS = 5


def load_contract() -> str:
    return (DATA / "contract.txt").read_text(encoding="utf-8")


def split_clauses(contract: str) -> dict[str, str]:
    """Map clause numbers such as '5.2' to the clause text."""
    clauses: dict[str, str] = {}
    for line in contract.splitlines():
        match = re.match(r"^(\d+\.\d+)\s+(.*)$", line.strip())
        if match:
            clauses[match.group(1)] = match.group(2)
    return clauses


def normalise(text: str) -> str:
    """Remove differences that do not change the words: case, spacing, quote style."""
    text = text.replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
    return re.sub(r"\s+", " ", text).strip().lower()


@dataclass
class QuoteCheck:
    clause: str
    quote: str
    ok: bool
    problem: str = ""  # "", "clause_not_found", "quote_too_short" or "quote_not_in_clause"


def verify_quote(clause: str, quote: str, clauses: dict[str, str]) -> QuoteCheck:
    if clause not in clauses:
        return QuoteCheck(clause, quote, False, "clause_not_found")
    if len(quote.split()) < MIN_QUOTE_WORDS:
        return QuoteCheck(clause, quote, False, "quote_too_short")
    if normalise(quote) not in normalise(clauses[clause]):
        return QuoteCheck(clause, quote, False, "quote_not_in_clause")
    return QuoteCheck(clause, quote, True)


NUMBER = re.compile(r"\d+(?:[.,]\d+)*")


def numbers(text: str) -> set[str]:
    """Every number in the text, without thousands separators: '18,500' -> '18500'."""
    without_refs = re.sub(r"\bclauses?\s+\d+(\.\d+)?", "", text, flags=re.IGNORECASE)
    return {n.replace(",", "") for n in NUMBER.findall(without_refs)}


def unsupported_numbers(answer: str, quotes: list[str]) -> list[str]:
    """Numbers the answer states that appear in none of the verified quotes."""
    return sorted(numbers(answer) - numbers(" ".join(quotes)))


def unsupported_names(answer: str, source: str) -> list[str]:
    """Capitalised words inside a sentence that never occur in the source.

    A rough check for invented parties, places and institutions. The first
    word of each sentence is skipped because it is capitalised anyway.
    """
    source_words = set(re.findall(r"[A-Za-z']+", source))
    missing = []
    for sentence in re.split(r"(?<=[.!?])\s+", answer):
        for word in re.findall(r"[A-Za-z']+", sentence)[1:]:
            if word[0].isupper() and word not in source_words:
                missing.append(word)
    return missing


def main() -> None:
    contract = load_contract()
    clauses = split_clauses(contract)
    print(f"{len(clauses)} clauses parsed\n")
    examples = [
        ("5.2", "The Customer shall pay each undisputed invoice within forty-five (45) days of the invoice date."),
        ("5.2", "the customer shall pay each   undisputed invoice within forty-five (45) days"),
        ("5.2", "The Customer shall pay invoices within 45 days."),
        ("5.4", "The Supplier may increase the Fees once per year by no more than 5%."),
        ("8.2", "The Supplier shall notify the Customer of any personal data breach within seventy-two (72) hours."),
        ("9.2", "limited to"),
    ]
    for clause, quote in examples:
        check = verify_quote(clause, quote, clauses)
        print(f"{'OK  ' if check.ok else 'FAIL'} {clause:<5} {check.problem or 'found':<20} {quote[:62]}")
    print()
    quote = clauses["5.2"]
    print("numbers not in the quote:", unsupported_numbers("Invoices must be paid within 30 days.", [quote]))
    print("numbers not in the quote:", unsupported_numbers("Invoices must be paid within 45 days.", [quote]))
    print("names not in the contract:", unsupported_names("The agreement is governed by the laws of the State of Delaware.", contract))
    print("names not in the contract:", unsupported_names("The agreement is governed by the laws of England and Wales.", contract))


if __name__ == "__main__":
    main()
