"""A simple PII scrubber: emails, phone numbers and order ids become placeholders.

    python -m ch04.scrub
"""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

DATA = Path(__file__).parent / "data"

# Order matters: order ids are scrubbed before phone numbers so that the
# digits in "A-10442" are not mistaken for part of a phone number.
PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("EMAIL", re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")),
    ("ORDER_ID", re.compile(r"\bA-\d{5}\b")),
    ("PHONE", re.compile(r"(?<!\w)\+?\(?\d[\d\s().-]{7,}\d")),
]

# Regexes cannot recognise names. These phrases are a cheap signal that a
# message probably contains one and needs a person to look at it.
NAME_HINTS = re.compile(r"\b(my name is|this is|i am called|regards,|thanks,)\s+[A-Z]", re.IGNORECASE)


def scrub(text: str) -> tuple[str, Counter]:
    """Replace personal data with placeholders. Returns the text and what was found."""
    found: Counter = Counter()
    for label, pattern in PATTERNS:
        text, n = pattern.subn(f"<{label}>", text)
        found[label] += n
    return text, found


def needs_review(text: str) -> bool:
    return bool(NAME_HINTS.search(text))


if __name__ == "__main__":
    tickets = [json.loads(line) for line in (DATA / "support_logs.jsonl").read_text().splitlines()]
    totals: Counter = Counter()
    examples: dict[str, tuple[str, str]] = {}
    flagged = 0
    for t in tickets:
        clean, found = scrub(t["message"])
        totals += found
        flagged += needs_review(clean)
        for label, n in found.items():
            if n and label not in examples:
                examples[label] = (t["message"], clean)
    print(f"{len(tickets)} tickets scrubbed")
    for label, _ in PATTERNS:
        print(f"  {label:<9} {totals[label]:>4} replaced")
    print(f"  flagged for manual review (possible name): {flagged}")
    print()
    for label, (before, after) in examples.items():
        print(f"{label}\n  before: {before}\n  after:  {after}")
    leaked = next(t["message"] for t in tickets if needs_review(t["message"]))
    print(f"\nWhat the regexes miss\n  after:  {scrub(leaked)[0]}")
