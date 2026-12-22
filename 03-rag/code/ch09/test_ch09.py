"""Run from the code/ folder:  python -m pytest ch09 -q"""

from .retrievers import Retrievers
from .search import Kvartal, evaluate, interleave, load_jsonl, rrf, score, shared_questions
from .steps import Models, decompose, expand, extract_filters, rewrite

R = Retrievers()


def test_baseline_matches_the_shared_numbers():
    result = evaluate(R.baseline, shared_questions())
    total = sum(recall * n for recall, _, n in result.values()) / 45
    assert round(total, 2) == 0.69


def test_rewrite_resolves_a_follow_up():
    item = load_jsonl("followups.jsonl")[0]
    assert rewrite(R.m.rewriter, item["question"], item["history"]) == "What was Nordholm's gross margin in the second quarter of 2025?"


def test_rewrite_leaves_a_standalone_question_alone():
    q = "Who takes over as the boss of Vintra in 2026?"
    assert rewrite(R.m.rewriter, q) == q


def test_expansion_keeps_names_and_periods():
    for variant in expand(R.m.expander, "How much did Nordholm sell in Q2 2025?"):
        assert "Nordholm" in variant and "2025" in variant


def test_rrf_prefers_chunks_that_several_lists_agree_on():
    kv = Kvartal()
    a, b = kv.search("Nordholm gross margin", 5), kv.search("Nordholm margin third quarter", 5)
    shared = {h.chunk.id for h in a} & {h.chunk.id for h in b}
    assert rrf([a, b], k=1)[0].chunk.id in shared


def test_interleave_represents_every_list():
    kv = Kvartal()
    merged = interleave([kv.search("Nordholm gross margin", 5), kv.search("Solvik gross margin", 5)], k=4)
    assert {h.chunk.meta["ticker"] for h in merged} == {"NORD", "SOLV"}


def test_strict_filter_returns_nothing_for_a_year_outside_the_corpus():
    q = {"question": "Who takes over as the boss of Vintra in 2026?"}
    assert R.strict_filter(q) == []
    assert len(R.safe_filter(q)) == 5


def test_inferred_quarter_is_flagged():
    assert extract_filters(Models().filters, "By how much did Nordholm put up its prices in the summer?")["inferred"] == ["quarter"]


def test_decomposition_finds_both_sides_of_a_comparison():
    item = load_jsonl("comparisons.jsonl")[0]
    assert len(decompose(R.m.decomposer, item["question"])) == 2
    assert score(R.decomposed(item), item)[0] == 1.0
