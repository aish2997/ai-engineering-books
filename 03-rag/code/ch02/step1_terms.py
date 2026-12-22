"""Step 1: turn text into search terms.

Run from the code/ folder:  python -m ch02.step1_terms
"""

from __future__ import annotations

from ragkit import STOPWORDS, terms

from .search import stem, tokenise

SENTENCE = "A two-week strike by warehouse workers in September disrupted deliveries and reduced turnover by an estimated DKK 140 million."
QUERY = "What did the walkout by Brenna's warehouse staff cost in lost sales?"


def main() -> None:
    print("text      :", SENTENCE)
    print("tokens    :", tokenise(SENTENCE))
    print("terms     :", terms(SENTENCE))
    print("stemmed   :", [stem(t) for t in terms(SENTENCE)])
    print()
    print("query     :", QUERY)
    print("terms     :", terms(QUERY))
    print("shared with the sentence:", sorted(set(terms(QUERY)) & set(terms(SENTENCE))))
    print()
    print(f"{len(STOPWORDS)} stopwords, for example:", sorted(STOPWORDS)[:12])
    print("numbers   :", tokenise("The gross margin was 24.2 percent on DKK 9,371 million."))


if __name__ == "__main__":
    main()
