"""Rules, classifier, model and hybrid on the same test set.  python -m ch12.compare

Accuracy is measured. Cost and model latency use the stated prices and timing
below, which are this book's illustration, not any provider's price list.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

from .data import load_tickets, split
from .routers import ClassifierRouter, HybridRouter, LLMRouter, Router, Routing, RulesRouter, train_pipeline
from .scripted_llm import make_model

TICKETS_PER_DAY = 40_000
PRICE_IN_PER_MTOK = 1.00  # dollars per million input tokens (illustrative small-model price)
PRICE_OUT_PER_MTOK = 5.00  # dollars per million output tokens (illustrative)
LARGE_MODEL_MULTIPLIER = 5  # illustrative: a large model at five times the small model's price
LLM_LATENCY_MS = 600  # illustrative time for one short model call
THRESHOLD = 0.8  # chosen on the validation set by ch12.threshold


@dataclass
class Result:
    name: str
    correct: int
    total: int
    llm_calls: int
    dollars: float  # for the test set

    @property
    def accuracy(self) -> float:
        return self.correct / self.total

    @property
    def llm_share(self) -> float:
        return self.llm_calls / self.total

    @property
    def dollars_per_day(self) -> float:
        return self.dollars / self.total * TICKETS_PER_DAY

    def mean_latency_ms(self, local_ms: float) -> float:
        return local_ms + self.llm_share * LLM_LATENCY_MS


def cost(routing: Routing) -> float:
    return (routing.input_tokens * PRICE_IN_PER_MTOK + routing.output_tokens * PRICE_OUT_PER_MTOK) / 1_000_000


def evaluate(name: str, router: Router, tickets: list[dict]) -> tuple[Result, list[Routing]]:
    routings = [router.route(t["text"]) for t in tickets]
    result = Result(
        name=name,
        correct=sum(r.category == t["label"] for r, t in zip(routings, tickets)),
        total=len(tickets),
        llm_calls=sum(r.source == "llm" for r in routings),
        dollars=sum(cost(r) for r in routings),
    )
    return result, routings


def classifier_ms_per_ticket(router: Router, tickets: list[dict]) -> float:
    start = time.perf_counter()
    for t in tickets:
        router.route(t["text"])
    return (time.perf_counter() - start) * 1000 / len(tickets)


def main() -> None:
    train, _, test = split(load_tickets())
    classifier = ClassifierRouter(train_pipeline(train))
    llm = LLMRouter(make_model())
    routers: list[tuple[str, Router]] = [
        ("rules", RulesRouter()),
        ("classifier", classifier),
        ("llm for every ticket", llm),
        (f"hybrid (threshold {THRESHOLD})", HybridRouter(classifier, llm, THRESHOLD)),
    ]
    measured = classifier_ms_per_ticket(classifier, test)
    # Rounded up to a whole millisecond so the printed table is the same on any laptop.
    local_ms = {"rules": 0.0, "llm for every ticket": 0.0}
    classifier_ms = 1.0 if measured < 1.0 else round(measured)

    print(f"{len(test)} test tickets; cost scaled to {TICKETS_PER_DAY:,} tickets a day")
    print(f"{'router':<24} {'accuracy':>9} {'llm calls':>10} {'cost/day':>9} {'mean latency':>13}")
    kept = {}
    for name, router in routers:
        result, routings = evaluate(name, router, test)
        kept[name] = routings
        latency = result.mean_latency_ms(local_ms.get(name, classifier_ms))
        print(
            f"{name:<24} {result.accuracy:>9.1%} {result.llm_share:>10.0%} "
            f"{'$' + format(result.dollars_per_day, '.2f'):>9} {latency:>10.0f} ms"
        )
    print(f"classifier time per ticket, measured here: {'under 1 ms' if measured < 1 else f'{measured:.0f} ms'}")

    print()
    print("accuracy by kind of ticket")
    print(f"{'router':<24} {'clear':>8} {'mixed':>8} {'vague':>8}")
    for name, _ in routers:
        cells = []
        for kind in ("clear", "mixed", "vague"):
            pairs = [(r, t) for r, t in zip(kept[name], test) if t["kind"] == kind]
            cells.append(f"{sum(r.category == t['label'] for r, t in pairs)}/{len(pairs)}")
        print(f"{name:<24} {cells[0]:>8} {cells[1]:>8} {cells[2]:>8}")

    print()
    print(f"cost per day if the model were a large one at {LARGE_MODEL_MULTIPLIER}x the price:")
    for name, router in routers[2:]:
        result, _ = evaluate(name, router, test)
        print(f"  {name:<24} ${result.dollars_per_day * LARGE_MODEL_MULTIPLIER:.2f}")

    one = kept["llm for every ticket"][0]
    print()
    print(f"one model call: {one.input_tokens} input tokens, {one.output_tokens} output tokens, ${cost(one):.6f}")


if __name__ == "__main__":
    main()
