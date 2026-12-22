"""Run from code/:  python -m pytest ch08 -q"""

from common import ScriptedModel
from ragkit import Chunk, Hit

from .fusion import min_max, rrf, weighted
from .mmr import mmr
from .rerank import OverlapScorer, model_rerank, rerank


def hit(cid: str, score: float, text: str = "text", title: str = "T") -> Hit:
    return Hit(Chunk(cid, "d", title, "S", text), score)


def test_rrf_rewards_agreement() -> None:
    a = [hit("x", 9.0), hit("y", 8.0), hit("z", 1.0)]
    b = [hit("y", 0.9), hit("w", 0.8), hit("x", 0.1)]
    fused = rrf([a, b], k=60)
    assert [h.chunk.id for h in fused] == ["y", "x", "w", "z"]
    assert abs(fused[0].score - (1 / 62 + 1 / 61)) < 1e-12


def test_rrf_ignores_score_scale() -> None:
    a = [hit("x", 9.0), hit("y", 8.0)]
    bigger = [hit("x", 9000.0), hit("y", 8000.0)]
    assert [h.chunk.id for h in rrf([a])] == [h.chunk.id for h in rrf([bigger])]


def test_weighted_extremes_reproduce_each_list() -> None:
    a = [hit("x", 9.0), hit("y", 8.0), hit("z", 1.0)]
    b = [hit("z", 0.9), hit("y", 0.8), hit("x", 0.1)]
    assert [h.chunk.id for h in weighted(a, b, alpha=1.0)] == ["x", "y", "z"]
    assert [h.chunk.id for h in weighted(a, b, alpha=0.0)] == ["z", "y", "x"]
    assert min_max(a) == {"x": 1.0, "y": 0.875, "z": 0.0}


def test_rerank_only_touches_the_candidates() -> None:
    hits = [hit("a", 3, "nothing here"), hit("b", 2, "the gross margin"), hit("c", 1, "gross margin margin")]
    out = rerank("gross margin", hits, OverlapScorer(), candidates=2)
    assert [h.chunk.id for h in out] == ["b", "a"]


def test_period_rule() -> None:
    q2 = Chunk("a", "d", "Report, second quarter 2025", "S", "Net sales were 5.")
    q1 = Chunk("b", "d", "Report, first quarter 2025", "S", "Net sales were 4.")
    plain, ruled = OverlapScorer(), OverlapScorer(period_rule=True)
    assert plain.score("sales in Q2 2025", [q1, q2])[0] == plain.score("sales in Q2 2025", [q1, q2])[1]
    assert ruled.score("sales in Q2 2025", [q1, q2])[1] > ruled.score("sales in Q2 2025", [q1, q2])[0]


def test_model_rerank_validates_the_reply() -> None:
    hits = [hit("a", 3), hit("b", 2), hit("c", 1)]
    model = ScriptedModel.replay(["[3, 3, 9, 1]", "no list here"])
    assert [h.chunk.id for h in model_rerank(model, "q", hits)] == ["c", "a", "b"]
    assert [h.chunk.id for h in model_rerank(model, "q", hits)] == ["a", "b", "c"]


def test_mmr_skips_a_duplicate() -> None:
    vectors = {"a": [1.0, 0.0], "a2": [1.0, 0.0], "b": [0.6, 0.8]}
    hits = [hit("a", 0.9), hit("a2", 0.9), hit("b", 0.5)]
    query = [1.0, 0.0]
    assert [h.chunk.id for h in mmr(query, hits, vectors, k=2, lam=1.0)] == ["a", "a2"]
    assert [h.chunk.id for h in mmr(query, hits, vectors, k=2, lam=0.4)] == ["a", "b"]
