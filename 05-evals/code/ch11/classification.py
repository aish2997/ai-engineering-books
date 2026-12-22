"""Confusion matrix and per-class metrics from scratch, on Helpline ticket routing.

Run from the code/ folder:  python -m ch11.classification
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from common import ScriptedModel, get_model

DATA = Path(__file__).parent / "data"
LABELS = ["orders", "refunds", "shipping", "warranty", "unknown"]

SYSTEM = (
    "Route the support ticket to exactly one queue: orders, refunds, shipping, "
    "warranty or unknown. Reply with the queue name only."
)


def _scripted_router(prompt: str, system: str) -> str:
    """Stand-in for the routing model, with the flaws we want the eval to find.

    It behaves like a model that latches on to surface words: anything that
    mentions a return or a fault goes to refunds, and it never says "unknown".
    """
    text = prompt.lower()
    if any(w in text for w in ("refund", "money back", "return", "broke", "faulty")):
        return "refunds"
    if any(w in text for w in ("warranty", "repair")):
        return "warranty"
    if any(w in text for w in ("deliver", "shipping", "courier", "tracking", "parcel", "arrived")):
        return "shipping"
    return "orders"


router = get_model(ScriptedModel(_scripted_router, name="router-v1"))


def route(ticket_text: str) -> str:
    reply = router.complete(ticket_text, system=SYSTEM).text.strip().lower()
    return reply if reply in LABELS else "unknown"  # anything unparseable is "unknown"


def load_tickets() -> list[dict]:
    lines = (DATA / "tickets.jsonl").read_text().splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def confusion_matrix(actual: list[str], predicted: list[str]) -> Counter:
    """Count every (actual, predicted) pair. That is the whole data structure."""
    return Counter(zip(actual, predicted))


def print_matrix(matrix: Counter, labels: list[str]) -> None:
    print(f"{'actual / predicted':<20}" + "".join(f"{label:>10}" for label in labels))
    for a in labels:
        print(f"{a:<20}" + "".join(f"{matrix[(a, p)]:>10}" for p in labels))


def per_class_metrics(matrix: Counter, labels: list[str]) -> dict[str, dict[str, float]]:
    metrics = {}
    for label in labels:
        tp = matrix[(label, label)]
        fp = sum(matrix[(a, label)] for a in labels if a != label)  # predicted it, wrongly
        fn = sum(matrix[(label, p)] for p in labels if p != label)  # missed it
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        metrics[label] = {"precision": precision, "recall": recall, "f1": f1, "support": tp + fn}
    return metrics


def accuracy(matrix: Counter) -> float:
    correct = sum(n for (a, p), n in matrix.items() if a == p)
    return correct / sum(matrix.values())


def macro_f1(metrics: dict[str, dict[str, float]]) -> float:
    """Plain average of per-class F1: every class counts the same, however rare."""
    return sum(m["f1"] for m in metrics.values()) / len(metrics)


# What one mistake of each kind costs Helpline, in minutes of human time.
# Default: a wrongly routed ticket is bounced back and re-queued (10 minutes).
DEFAULT_COST = 10
COSTS = {
    ("warranty", "refunds"): 45,  # customer is told to send back an item that should be repaired
    ("unknown", "orders"): 25,  # a bot answers something no bot should answer
    ("unknown", "shipping"): 25,
    ("unknown", "refunds"): 25,
    ("unknown", "warranty"): 25,
}


def total_cost(matrix: Counter) -> int:
    return sum(n * COSTS.get((a, p), DEFAULT_COST) for (a, p), n in matrix.items() if a != p)


def main() -> None:
    tickets = load_tickets()
    actual = [t["label"] for t in tickets]
    predicted = [route(t["text"]) for t in tickets]
    matrix = confusion_matrix(actual, predicted)

    print(f"Tickets: {len(tickets)}   accuracy: {accuracy(matrix):.2f}\n")
    print_matrix(matrix, LABELS)

    metrics = per_class_metrics(matrix, LABELS)
    print(f"\n{'class':<10}{'precision':>10}{'recall':>8}{'f1':>6}{'support':>9}")
    for label, m in metrics.items():
        print(f"{label:<10}{m['precision']:>10.2f}{m['recall']:>8.2f}{m['f1']:>6.2f}{m['support']:>9}")
    print(f"\nmacro F1: {macro_f1(metrics):.2f}")

    # A router that always says "orders" (the biggest class), for comparison.
    lazy = confusion_matrix(actual, ["orders"] * len(actual))
    print(f"always-'orders' baseline: accuracy {accuracy(lazy):.2f}, "
          f"macro F1 {macro_f1(per_class_metrics(lazy, LABELS)):.2f}")

    print(f"\ncost of errors: {total_cost(matrix)} minutes "
          f"({total_cost(matrix) / len(tickets):.1f} per ticket)")
    worst = max(((a, p) for (a, p) in matrix if a != p), key=lambda k: matrix[k] * COSTS.get(k, DEFAULT_COST))
    print(f"most expensive confusion: {worst[0]} -> {worst[1]} "
          f"({matrix[worst]} tickets, {matrix[worst] * COSTS.get(worst, DEFAULT_COST)} minutes)")


if __name__ == "__main__":
    main()
