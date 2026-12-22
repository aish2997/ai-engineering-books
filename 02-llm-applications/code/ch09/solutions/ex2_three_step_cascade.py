"""Exercise 2: a three-step cascade, small > medium > large.

Run from code/: python -m ch09.solutions.ex2_three_step_cascade
"""

from ch09.report import HEADER, at_traffic_mix, row, score
from ch09.routing import cascade, unsure
from ch09.tiers import Result, Ticket, Tier, classify, large, load_tickets, medium, small


def cascade3(ticket: Ticket, tiers: list[Tier], threshold: float = 0.80) -> Result:
    cost = latency = 0.0
    path: list[str] = []
    for i, tier in enumerate(tiers):
        result = classify(tier, ticket)
        cost, latency = cost + result.cost, latency + result.latency
        path.append(tier.name)
        last = i == len(tiers) - 1
        if last or not unsure(result, threshold):
            return Result(ticket.id, result.intent, result.confidence, cost, latency, ">".join(path))
    raise AssertionError("unreachable")


def main() -> None:
    tickets = load_tickets()
    two = [cascade(t, small(), large()) for t in tickets]
    three = [cascade3(t, [small(), medium(), large()]) for t in tickets]
    print(HEADER)
    for name, results in (("small>large", two), ("small>medium>large", three)):
        print(row(score(name, tickets, results)))
        accuracy, per_day, latency = at_traffic_mix(tickets, results)
        print(f"{'':<22}at production mix: {accuracy:.1%} correct, ${per_day:.0f}/day, {latency:.2f} s mean")
    stopped_at_medium = [r.ticket_id for r in three if r.path == "small>medium"]
    print(f"\nstopped at medium: {', '.join(stopped_at_medium)}")
    print("Same accuracy for less money, because medium settles 8 of the 11 escalations. The price is")
    print("the tail: a ticket that goes all the way up waits for three calls, so p95 latency is worse.")


if __name__ == "__main__":
    main()
