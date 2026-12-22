"""Exercise 1: extend the scrubber to payment card numbers, with tests.

    python -m ch04.solutions.ex1_scrub_cards
"""

import re

from ch04.scrub import PATTERNS, scrub

# 13 to 19 digits, optionally grouped with spaces or dashes.
CARD = re.compile(r"\b(?:\d[ -]?){12,18}\d\b")

# Cards go first: otherwise the phone pattern would claim the digits.
PATTERNS.insert(0, ("CARD", CARD))

TESTS = {
    "My card 4111 1111 1111 1111 was charged twice.": "My card <CARD> was charged twice.",
    "Card 4111-1111-1111-1111, order A-10442.": "Card <CARD>, order <ORDER_ID>.",
    "Call me on +44 7700 900123.": "Call me on <PHONE>.",
    "It took 5 business days.": "It took 5 business days.",
}

if __name__ == "__main__":
    for before, want in TESTS.items():
        got, _ = scrub(before)
        print("ok  " if got == want else "FAIL", got)
