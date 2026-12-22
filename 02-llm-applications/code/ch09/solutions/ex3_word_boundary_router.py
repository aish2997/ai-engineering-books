"""Exercise 3: the router's keyword bug ("charge" matches "charger").

Run from code/: python -m ch09.solutions.ex3_word_boundary_router
"""

import re

from ch09.report import HEADER, row, score
from ch09.routing import TOPIC_WORDS, route
from ch09.tiers import classify, large, load_tickets, small


def topics_whole_words(text: str) -> list[str]:
    """Match keywords at word starts and allow common endings, not any substring."""
    lowered = text.lower()
    found = []
    for topic, words in TOPIC_WORDS.items():
        if any(re.search(rf"\b{re.escape(w)}(s|d|ed|ing)?\b", lowered) for w in words):
            found.append(topic)
    return found


def looks_easy(text: str) -> bool:
    return len(topics_whole_words(text)) == 1 and len(text.split()) <= 25


def main() -> None:
    tickets = load_tickets()
    cheap, strong = small(), large()
    before = [route(t, cheap, strong) for t in tickets]
    after = [classify(cheap if looks_easy(t.text) else strong, t) for t in tickets]
    print(HEADER)
    print(row(score("router (substring)", tickets, before)))
    print(row(score("router (whole word)", tickets, after)))
    moved = [t.id for t, b, a in zip(tickets, before, after) if b.path != a.path]
    print(f"\ntickets that changed model: {', '.join(moved)}")
    print("T34 ('charger') now goes to the large model and is right. But 'cancelled' no longer matches")
    print("'cancel', so T30 looks like a one-topic ticket, goes to the small model and is wrong.")
    print("Editing a rule moves errors around. Re-run the test set after every change.")


if __name__ == "__main__":
    main()
