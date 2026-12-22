"""Exercise 3: find where each verified quote sits in the source, for highlighting.

Run from code/: python -m ch10.solutions.ex3_offsets
"""

import re

from ch10.lexa import ask_with_quotes, lexa_model
from ch10.verify import load_contract


def locate(quote: str, source: str) -> tuple[int, int] | None:
    """Character offsets of the quote in the original text, ignoring case and spacing."""
    pattern = r"\s+".join(re.escape(word) for word in quote.split())
    match = re.search(pattern, source, flags=re.IGNORECASE)
    return (match.start(), match.end()) if match else None


def main() -> None:
    contract = load_contract()
    outcome = ask_with_quotes(lexa_model(), contract, "What is the cap on each party's liability?")
    print(outcome.answer + "\n")
    for check in outcome.quotes:
        span = locate(check.quote, contract)
        assert span is not None
        start, end = span
        print(f"clause {check.clause}: characters {start}-{end}")
        print(f"  ...{contract[max(0, start - 25):start]}[[{contract[start:end]}]]{contract[end:end + 15]}...")
    print("\nThe interface highlights the span in the document itself, so the reader sees the quote in context.")


if __name__ == "__main__":
    main()
