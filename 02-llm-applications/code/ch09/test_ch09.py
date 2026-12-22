"""Run from code/: python -m pytest ch09 -q"""

from ch09.fallback import run, strict_parse, tolerant_parse
from ch09.report import at_traffic_mix, p95, score
from ch09.routing import cascade, looks_easy, route, topics, unsure
from ch09.tiers import INTENTS, Result, classify, large, load_tickets, medium, parse, small

TICKETS = load_tickets()


def correct(results) -> int:
    return sum(r.intent == t.intent for t, r in zip(TICKETS, results))


def test_test_set_shape():
    assert len(TICKETS) == 40
    assert sum(t.hard for t in TICKETS) == 12
    assert {t.intent for t in TICKETS} == set(INTENTS)


def test_parse_rejects_labels_outside_the_list():
    assert parse('{"intent": "payment", "confidence": 0.9}') == ("payment", 0.9)
    assert parse('{"intent": "billing", "confidence": 0.9}')[0] is None
    assert parse("not json") == (None, 0.0)


def test_each_tier_alone():
    assert correct([classify(large(), t) for t in TICKETS]) == 39
    assert correct([classify(medium(), t) for t in TICKETS]) == 35
    assert correct([classify(medium("high"), t) for t in TICKETS]) == 38
    assert correct([classify(small(), t) for t in TICKETS]) == 30


def test_small_is_cheapest_and_fastest():
    ticket = TICKETS[0]
    s, m, l = (classify(tier, ticket) for tier in (small(), medium(), large()))
    assert s.cost < m.cost < l.cost
    assert s.latency < m.latency < l.latency


def test_router_rule():
    assert topics("How much is express shipping?") == ["shipping"]
    assert looks_easy("How much is express shipping?")
    assert not looks_easy("I cancelled order A-6001 yesterday but my card was still charged today.")
    assert "payment" in topics("Can I swap the charger in my order?")  # the substring bug the chapter discusses


def test_router_and_cascade_totals():
    routed = [route(t, small(), large()) for t in TICKETS]
    cascaded = [cascade(t, small(), large()) for t in TICKETS]
    assert correct(routed) == 35
    assert correct(cascaded) == 37
    assert sum(">" in r.path for r in cascaded) == 11


def test_escalation_adds_both_costs_and_latencies():
    hard = next(t for t in TICKETS if t.id == "T29")
    first, second = classify(small(), hard), classify(large(), hard)
    both = cascade(hard, small(), large())
    assert both.path == "small>large"
    assert abs(both.cost - (first.cost + second.cost)) < 1e-12
    assert abs(both.latency - (first.latency + second.latency)) < 1e-12


def test_unsure_covers_invalid_and_low_confidence():
    assert unsure(Result("x", None, 0.99, 0, 0, "small"), 0.8)
    assert unsure(Result("x", "payment", 0.5, 0, 0, "small"), 0.8)
    assert not unsure(Result("x", "payment", 0.9, 0, 0, "small"), 0.8)


def test_p95_and_traffic_mix():
    assert p95([float(i) for i in range(1, 41)]) == 38.0
    results = [classify(large(), t) for t in TICKETS]
    accuracy, per_day, _ = at_traffic_mix(TICKETS, results)
    assert 0.99 < accuracy < 1.0
    assert per_day > 0
    assert score("large", TICKETS, results).wrong_ids == ["T31"]


def test_fallback_needs_a_tolerant_parser():
    assert run(TICKETS, strict_parse) == (20, 15, 0)
    assert run(TICKETS, tolerant_parse) == (35, 15, 15)
