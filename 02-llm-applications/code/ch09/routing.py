"""A router and a cascade over the tiers. `python -m ch09.routing` from code/."""

from __future__ import annotations

from ch09.report import HEADER, at_traffic_mix, row, score
from ch09.tiers import Result, Ticket, Tier, classify, large, load_tickets, medium, small

# --- routing: decide before any model call ----------------------------------

TOPIC_WORDS: dict[str, tuple[str, ...]] = {
    "order_status": ("where is", "track", "status", "arrive"),
    "return_refund": ("refund", "return", "money back"),
    "shipping": ("shipping", "deliver", "express"),
    "warranty": ("warranty", "stopped working", "defect", "faulty"),
    "order_change": ("cancel", "wrong address"),
    "payment": ("charge", "card", "invoice"),
    "account": ("password", "log in", "account"),
}


def topics(text: str) -> list[str]:
    lowered = text.lower()
    return [topic for topic, words in TOPIC_WORDS.items() if any(w in lowered for w in words)]


def looks_easy(text: str) -> bool:
    """One recognisable topic and a short message: send it to the small model."""
    return len(topics(text)) == 1 and len(text.split()) <= 25


def route(ticket: Ticket, cheap: Tier, strong: Tier) -> Result:
    return classify(cheap if looks_easy(ticket.text) else strong, ticket)


# --- cascade: try the small model, escalate when unsure ----------------------


def unsure(result: Result, threshold: float) -> bool:
    return result.intent is None or result.confidence < threshold


def cascade(ticket: Ticket, cheap: Tier, strong: Tier, threshold: float = 0.80) -> Result:
    first = classify(cheap, ticket)
    if not unsure(first, threshold):
        return first
    second = classify(strong, ticket)
    # The user waited for both calls and you paid for both.
    return Result(
        ticket.id,
        second.intent,
        second.confidence,
        cost=first.cost + second.cost,
        latency=first.latency + second.latency,
        path=f"{first.path}>{second.path}",
    )


def main() -> None:
    tickets = load_tickets()
    cheap, strong = small(), large()

    routed = [route(t, cheap, strong) for t in tickets]
    cascaded = [cascade(t, cheap, strong) for t in tickets]

    options = {t.name: [classify(t, x) for x in tickets] for t in (large(), medium(), medium("high"), small())}
    options["router"], options["cascade"] = routed, cascaded

    print(HEADER)
    for name, results in options.items():
        print(row(score(name, tickets, results)))
    r, c = score("router", tickets, routed), score("cascade", tickets, cascaded)

    to_small = [x for x in routed if x.path == "small"]
    print(f"\nrouter: {len(to_small)} of {len(tickets)} tickets went to the small model; wrong on {', '.join(r.wrong_ids)}")
    hard_to_small = [t.id for t, x in zip(tickets, routed) if t.hard and x.path == "small"]
    print(f"        hard tickets the rule sent to the small model: {', '.join(hard_to_small)}")

    escalated = [t for t, x in zip(tickets, cascaded) if ">" in x.path]
    first_try = {t.id: classify(cheap, t) for t in escalated}
    needless = [t.id for t in escalated if first_try[t.id].intent == t.intent]
    print(f"cascade: {len(escalated)} of {len(tickets)} tickets escalated; wrong on {', '.join(c.wrong_ids)}")
    print(f"        escalated although the small model was right: {', '.join(needless)}")

    print("\nRe-weighted to production traffic (90% routine, 10% hard):")
    print(f"{'option':<22}{'accuracy':>9}{'$/day':>9}{'mean s':>8}")
    for name, results in options.items():
        accuracy, per_day, latency = at_traffic_mix(tickets, results)
        print(f"{name:<22}{accuracy:>9.1%}{per_day:>9.0f}{latency:>8.2f}")


if __name__ == "__main__":
    main()
