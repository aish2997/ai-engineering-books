"""Run from the code/ folder:  python -m pytest ch02 -q"""

from __future__ import annotations

import math

from ragkit import BM25Index, Chunk, Hit, chunk_corpus, load_corpus, load_questions, mrr, recall_at_k

from .search import InvertedIndex, idf_bm25, ndcg_at_k, precision_at_k, search_bm25, search_tfidf, stem, tf_part, tokenise

CHUNKS = chunk_corpus(load_corpus())
QUESTIONS = [q for q in load_questions() if q["doc_id"]]


def test_tokenise_keeps_decimals_and_splits_thousands() -> None:
    assert tokenise("Margin was 24.2 percent on DKK 9,371 million.") == ["margin", "was", "24.2", "percent", "on", "dkk", "9", "371", "million"]


def test_stem_merges_plurals() -> None:
    assert stem("deliveries") == stem("delivery") == "delivery"
    assert stem("workers") == "worker"


def test_inverted_bm25_matches_the_shared_index_on_every_question() -> None:
    index, shared = InvertedIndex(CHUNKS), BM25Index(CHUNKS)
    for q in QUESTIONS:
        ours, theirs = search_bm25(index, q["question"], k=5), shared.search(q["question"], k=5)
        assert [round(h.score, 9) for h in ours] == [round(h.score, 9) for h in theirs]
        assert recall_at_k(ours, q) == recall_at_k(theirs, q) and mrr(ours, q) == mrr(theirs, q)


def test_rare_terms_weigh_more() -> None:
    assert idf_bm25(120, 1) > idf_bm25(120, 30) > idf_bm25(120, 120) > 0


def test_term_frequency_saturates_and_long_chunks_are_penalised() -> None:
    assert tf_part(10, 100, 100.0) < 2.5 == 1.5 + 1  # never reaches k1 + 1
    assert tf_part(2, 200, 100.0) < tf_part(2, 100, 100.0) < tf_part(2, 50, 100.0)


def test_metrics_on_a_hand_made_ranking() -> None:
    question = {"doc_id": "D", "section": "S"}
    good, bad = Chunk("D#s-1", "D", "t", "S", "x"), Chunk("E#s-1", "E", "t", "S", "x")
    hits = [Hit(bad, 3.0), Hit(bad, 2.0), Hit(good, 1.0)]
    assert recall_at_k(hits, question, k=5) == 1.0 and recall_at_k(hits, question, k=2) == 0.0
    assert precision_at_k(hits, question, k=5) == 0.2
    assert mrr(hits, question) == 1 / 3
    assert math.isclose(ndcg_at_k(hits, question, k=5), 1 / math.log2(4))


def test_bm25_beats_tfidf_on_the_shared_questions() -> None:
    index = InvertedIndex(CHUNKS)
    def mean_mrr(search) -> float:
        return sum(mrr(search(index, q["question"], 5), q) for q in QUESTIONS) / len(QUESTIONS)
    assert mean_mrr(search_bm25) > mean_mrr(search_tfidf)
