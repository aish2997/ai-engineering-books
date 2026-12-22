"""Text retrieval on a question whose answer is a computation.

    python -m ch13.text_fails
"""

from common import get_model
from ragkit import BM25Index, answer, chunk_corpus, load_corpus, reader_model

QUESTION = "Which company had the highest average operating margin in 2025?"


def main() -> None:
    index = BM25Index(chunk_corpus(load_corpus()))
    hits = index.search(QUESTION, k=5)
    print("Q:", QUESTION, "\n\nTop 5 chunks:")
    for hit in hits:
        print(f"  {hit.score:5.2f}  {hit.chunk.id:34s} {hit.chunk.text[:70]}...")
    result = answer(get_model(reader_model()), QUESTION, hits)
    print("\nA:", result.text)
    print("\nNeeded: 20 operating margins (5 companies x 4 quarters). Reports represented in the top 5:",
          len({h.chunk.doc_id for h in hits}))


if __name__ == "__main__":
    main()
