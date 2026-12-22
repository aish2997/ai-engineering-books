"""Run from the code/ folder:  python -m pytest ch12 -q"""

from decimal import Decimal
from datetime import date

from .compare import THRESHOLD, evaluate
from .data import CATEGORIES, load_tickets, split
from .exact_answers import find_order_ids, refund_quote
from .generate_tickets import SEED, make_ticket
from .routers import ClassifierRouter, HybridRouter, LLMRouter, RulesRouter, train_pipeline
from .scripted_llm import make_model, parse_category

import random


def test_dataset_is_reproducible():
    rng = random.Random(SEED)
    regenerated = [make_ticket(i, rng) for i in range(1, 1001)]
    assert regenerated == load_tickets()


def test_every_label_is_a_known_category():
    assert {t["label"] for t in load_tickets()} == set(CATEGORIES)


def test_every_router_has_the_same_interface():
    train, _, test = split(load_tickets())
    classifier = ClassifierRouter(train_pipeline(train))
    llm = LLMRouter(make_model())
    for router in (RulesRouter(), classifier, llm, HybridRouter(classifier, llm, THRESHOLD)):
        routing = router.route(test[0]["text"])
        assert routing.category in CATEGORIES
        assert 0.0 <= routing.confidence <= 1.0


def test_hybrid_beats_classifier_and_calls_the_model_less_than_half_the_time():
    train, _, test = split(load_tickets())
    classifier = ClassifierRouter(train_pipeline(train))
    hybrid = HybridRouter(classifier, LLMRouter(make_model()), THRESHOLD)
    alone, _ = evaluate("classifier", classifier, test)
    both, _ = evaluate("hybrid", hybrid, test)
    assert both.accuracy > alone.accuracy
    assert both.llm_share < 0.5


def test_model_output_is_checked():
    assert parse_category('{"category": "refund_status"}') == "refund_status"
    assert parse_category('{"category": "refunds"}') is None
    assert parse_category("Sure! The category is refund_status.") is None


def test_order_id_regex_ignores_longer_numbers():
    assert find_order_ids("order a-2917, not A-29170") == ["A-2917"]


def test_refund_quote_rounds_half_up_and_flags_approval():
    quote = refund_quote(Decimal("249.99"), date(2026, 11, 20), date(2026, 12, 1), opened=True)
    assert quote["fee"] == Decimal("37.50")
    assert quote["needs_approval"] is True
