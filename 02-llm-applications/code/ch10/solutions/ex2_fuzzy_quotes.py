"""Exercise 2: accept near-verbatim quotes, and see what else gets through.

Run from code/: python -m ch10.solutions.ex2_fuzzy_quotes
"""

import json
from difflib import SequenceMatcher

from ch10.script import SCRIPT
from ch10.verify import load_contract, normalise, split_clauses


def best_ratio(quote: str, clause_text: str) -> float:
    """Similarity between the quote and the closest window of the clause, 0 to 1."""
    quote, clause_text = normalise(quote), normalise(clause_text)
    if quote in clause_text:
        return 1.0
    q_words, c_words = quote.split(), clause_text.split()
    width = len(q_words)
    windows = [" ".join(c_words[i:i + width]) for i in range(max(1, len(c_words) - width + 1))]
    return max(SequenceMatcher(None, quote, w).ratio() for w in windows + [clause_text])


def main() -> None:
    clauses = split_clauses(load_contract())
    print(f"{'question':<9}{'clause':<8}{'similarity':>10}  quote")
    for qid in ("Q06", "Q12", "Q14"):
        first = json.loads(SCRIPT[qid]["quoted"][0])
        for quote in first["quotes"]:
            text = clauses.get(quote["clause"]) or clauses["5.1"]
            print(f"{qid:<9}{quote['clause']:<8}{best_ratio(quote['text'], text):>10.2f}  {quote['text'][:60]}")
    print("\nA threshold between the first value and the other two would accept the tidied-up quote (Q06)")
    print("and reject the invented ones here. On other documents the gap may not exist: an invented")
    print("sentence that reuses a clause's opening words can score high. If you loosen the match, show")
    print("the user the contract's own words (the matched span), never the model's version of them.")


if __name__ == "__main__":
    main()
