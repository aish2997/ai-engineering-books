"""Keyword search and vector search fail on different questions.

Run from code/:  python -m ch08.misses
"""

from collections import Counter

from ragkit import BM25Index, VectorIndex, chunk_corpus, load_corpus, recall_at_k

from .measure import HEADER, KINDS, NOTE, answerable, evaluate


def main() -> None:
    chunks = chunk_corpus(load_corpus())
    keyword, vector = BM25Index(chunks), VectorIndex(chunks)  # VectorIndex uses the toy embedder
    questions = answerable()

    print(HEADER)
    print(evaluate("keyword (BM25)", lambda q: keyword.search(q, k=50)).row())
    print(evaluate("vector (toy embedder)", lambda q: vector.search(q, k=50)).row())
    print(NOTE)

    for k in (5, 20):
        table: dict[str, Counter[str]] = {kind: Counter() for kind in KINDS}
        for q in questions:
            kw = recall_at_k(keyword.search(q["question"], k=k), q, k)
            vec = recall_at_k(vector.search(q["question"], k=k), q, k)
            table[q["kind"]][{(1, 1): "both", (1, 0): "keyword only", (0, 1): "vector only", (0, 0): "neither"}[int(kw), int(vec)]] += 1
        print(f"\nwho finds the right chunk in the top {k}")
        print(f"{'kind':12s}{'both':>6s}{'keyword only':>14s}{'vector only':>13s}{'neither':>9s}{'either':>8s}")
        total: Counter[str] = Counter()
        for kind in KINDS:
            c = table[kind]
            total.update(c)
            print(f"{kind:12s}{c['both']:>6d}{c['keyword only']:>14d}{c['vector only']:>13d}{c['neither']:>9d}"
                  f"{c['both'] + c['keyword only'] + c['vector only']:>8d}")
        print(f"{'all':12s}{total['both']:>6d}{total['keyword only']:>14d}{total['vector only']:>13d}{total['neither']:>9d}"
              f"{total['both'] + total['keyword only'] + total['vector only']:>8d}")

    print("\ntwo questions, each found by one search and missed by the other (rank of the right chunk in the top 50):")
    for qid in ("KALD-2025-Q1-event", "BREN-2025-Q4-sales"):
        q = next(x for x in questions if x["id"] == qid)
        ranks = []
        for index in (keyword, vector):
            hits = index.search(q["question"], k=50)
            rank = next((n for n, h in enumerate(hits, 1) if h.chunk.doc_id == q["doc_id"] and h.chunk.section == q["section"]), None)
            ranks.append(rank)
        print(f"  keyword rank {ranks[0]!s:>4s}   vector rank {ranks[1]!s:>4s}   {q['question']}")


if __name__ == "__main__":
    main()
