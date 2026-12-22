"""Score a list of results against the test set and print one table row."""

from __future__ import annotations

from dataclasses import dataclass

from ch09.tiers import Result, Ticket

TICKETS_PER_DAY = 40_000


@dataclass
class Score:
    name: str
    correct: int
    total: int
    hard_correct: int
    hard_total: int
    cost_per_1000: float
    mean_latency: float
    p95_latency: float
    wrong_ids: list[str]

    @property
    def accuracy(self) -> float:
        return self.correct / self.total

    @property
    def cost_per_day(self) -> float:
        return self.cost_per_1000 * TICKETS_PER_DAY / 1000


def p95(values: list[float]) -> float:
    """Nearest-rank 95th percentile: the value 95% of requests are at or under."""
    ordered = sorted(values)
    rank = max(1, -(-95 * len(ordered) // 100))  # ceil(0.95 * n)
    return ordered[rank - 1]


def score(name: str, tickets: list[Ticket], results: list[Result]) -> Score:
    wrong = [t.id for t, r in zip(tickets, results) if r.intent != t.intent]
    hard = [t for t in tickets if t.hard]
    latencies = [r.latency for r in results]
    return Score(
        name=name,
        correct=len(tickets) - len(wrong),
        total=len(tickets),
        hard_correct=sum(1 for t in hard if t.id not in wrong),
        hard_total=len(hard),
        cost_per_1000=sum(r.cost for r in results) / len(results) * 1000,
        mean_latency=sum(latencies) / len(latencies),
        p95_latency=p95(latencies),
        wrong_ids=wrong,
    )


HEADER = f"{'option':<22}{'correct':>9}{'hard':>7}{'$/1,000':>10}{'$/day':>9}{'mean s':>8}{'p95 s':>7}"


def row(s: Score) -> str:
    return (
        f"{s.name:<22}{s.correct:>6}/{s.total}{s.hard_correct:>4}/{s.hard_total}"
        f"{s.cost_per_1000:>10.2f}{s.cost_per_day:>9.0f}{s.mean_latency:>8.2f}{s.p95_latency:>7.2f}"
    )


def at_traffic_mix(tickets: list[Ticket], results: list[Result], routine_share: float = 0.90) -> tuple[float, float, float]:
    """Accuracy, dollars per day and mean latency if `routine_share` of real traffic is routine.

    The test set is 30% hard tickets on purpose. Production is not, so each
    ticket is weighted by how common its kind is in real traffic.
    """
    n_hard = sum(t.hard for t in tickets)
    weight = {True: (1 - routine_share) / n_hard, False: routine_share / (len(tickets) - n_hard)}
    accuracy = sum(weight[t.hard] for t, r in zip(tickets, results) if r.intent == t.intent)
    cost = sum(weight[t.hard] * r.cost for t, r in zip(tickets, results))
    latency = sum(weight[t.hard] * r.latency for t, r in zip(tickets, results))
    return accuracy, cost * TICKETS_PER_DAY, latency
