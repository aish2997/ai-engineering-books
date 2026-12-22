"""Pick a confidence threshold on the validation set.  python -m ch12.threshold"""

from __future__ import annotations

from .data import load_tickets, split, texts
from .routers import train_pipeline

THRESHOLDS = [0.0, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]


def confident_predictions(pipeline, tickets: list[dict]) -> list[tuple[str, float, dict]]:
    """(predicted category, confidence, ticket) for each ticket."""
    probabilities = pipeline.predict_proba(texts(tickets))
    return [
        (str(pipeline.classes_[row.argmax()]), float(row.max()), ticket)
        for row, ticket in zip(probabilities, tickets)
    ]


def coverage_table(predictions: list[tuple[str, float, dict]]) -> list[dict]:
    rows = []
    for threshold in THRESHOLDS:
        kept = [(p, t) for p, confidence, t in predictions if confidence >= threshold]
        right = sum(p == t["label"] for p, t in kept)
        rows.append(
            {
                "threshold": threshold,
                "kept": len(kept),
                "coverage": len(kept) / len(predictions),
                "errors": len(kept) - right,
                "accuracy": right / len(kept) if kept else 0.0,
            }
        )
    return rows


def pick_threshold(rows: list[dict], max_error_rate: float) -> float:
    """The lowest threshold whose kept tickets meet the error target."""
    for row in rows:
        if 1 - row["accuracy"] <= max_error_rate:
            return row["threshold"]
    return THRESHOLDS[-1]


def print_table(rows: list[dict]) -> None:
    print("  threshold   kept   coverage   errors in kept   accuracy on kept")
    for r in rows:
        print(
            f"  {r['threshold']:>9.1f}   {r['kept']:>4}   {r['coverage']:>8.0%}   "
            f"{r['errors']:>14}   {r['accuracy']:>16.1%}"
        )


def main() -> None:
    train, validation, test = split(load_tickets())
    pipeline = train_pipeline(train)

    print(f"validation set ({len(validation)} tickets)")
    rows = coverage_table(confident_predictions(pipeline, validation))
    print_table(rows)
    threshold = pick_threshold(rows, max_error_rate=0.02)
    print(f"lowest threshold with at most 2% errors on kept tickets: {threshold}")

    print()
    predictions = confident_predictions(pipeline, test)
    print(f"test set ({len(test)} tickets), same thresholds")
    print_table(coverage_table(predictions))

    print()
    print(f"what falls below {threshold} on the test set:")
    below = [(p, c, t) for p, c, t in predictions if c < threshold]
    for kind in ("clear", "mixed", "vague"):
        total = sum(t["kind"] == kind for _, _, t in predictions)
        print(f"  {kind:<6} {sum(t['kind'] == kind for _, _, t in below):>3} of {total}")
    predicted, confidence, ticket = min(below, key=lambda row: row[1])
    print(f"least confident: {ticket['text']!r}")
    print(f"  predicted {predicted} at {confidence:.2f}, true {ticket['label']}")


if __name__ == "__main__":
    main()
