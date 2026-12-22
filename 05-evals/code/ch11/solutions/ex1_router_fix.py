"""Exercise 1: fix the router's two worst confusions and compare the matrices.

Run from the code/ folder:  python -m ch11.solutions.ex1_router_fix
"""

from ch11.classification import (
    LABELS, accuracy, confusion_matrix, load_tickets, macro_f1, per_class_metrics, print_matrix, route, total_cost,
)

OFF_TOPIC = ("job", "complain", "which is better", "test please ignore")
FAULT = ("warranty", "repair", "broke", "faulty", "stopped working", "flickering")


def route_v2(text: str) -> str:
    """Fault words are checked before return words, and off-topic tickets get 'unknown'."""
    t = text.lower()
    if any(w in t for w in OFF_TOPIC):
        return "unknown"
    if any(w in t for w in FAULT):
        return "warranty"
    if any(w in t for w in ("refund", "money back", "return", "send back")):
        return "refunds"
    if any(w in t for w in ("deliver", "shipping", "courier", "tracking", "parcel", "arrived", "get here")):
        return "shipping"
    return "orders"


def main() -> None:
    tickets = load_tickets()
    actual = [t["label"] for t in tickets]
    for name, fn in (("v1", route), ("v2", route_v2)):
        matrix = confusion_matrix(actual, [fn(t["text"]) for t in tickets])
        metrics = per_class_metrics(matrix, LABELS)
        print(f"router {name}: accuracy {accuracy(matrix):.2f}  macro F1 {macro_f1(metrics):.2f}  "
              f"warranty recall {metrics['warranty']['recall']:.2f}  unknown recall {metrics['unknown']['recall']:.2f}  "
              f"cost {total_cost(matrix)} min")
    print()
    print_matrix(matrix, LABELS)
    # Note: v2 was written while looking at these 42 tickets, so its score here is
    # optimistic. Measure it on tickets it has not seen before believing it.


if __name__ == "__main__":
    main()
