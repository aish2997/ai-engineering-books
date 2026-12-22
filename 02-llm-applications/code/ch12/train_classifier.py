"""Train the ticket classifier and measure it.  python -m ch12.train_classifier"""

from __future__ import annotations

from collections import Counter

import numpy as np
from sklearn.metrics import classification_report

from .data import labels, load_tickets, split, texts
from .routers import train_pipeline


def top_features(pipeline, category: str, n: int = 6) -> list[str]:
    """The words whose presence pushes hardest towards `category`."""
    vectorizer, classifier = pipeline.steps[0][1], pipeline.steps[1][1]
    row = list(classifier.classes_).index(category)
    names = vectorizer.get_feature_names_out()
    return [str(names[i]) for i in np.argsort(classifier.coef_[row])[::-1][:n]]


def main() -> None:
    train, _, test = split(load_tickets())
    pipeline = train_pipeline(train)
    n_features = len(pipeline.steps[0][1].get_feature_names_out())
    print(f"trained on {len(train)} tickets, {n_features} features")

    predicted = pipeline.predict(texts(test))
    correct = sum(p == t["label"] for p, t in zip(predicted, test))
    print(f"test accuracy: {correct}/{len(test)} = {correct / len(test):.1%}")
    for kind in ("clear", "mixed", "vague"):
        pairs = [(p, t) for p, t in zip(predicted, test) if t["kind"] == kind]
        right = sum(p == t["label"] for p, t in pairs)
        print(f"  {kind:<6} {right:>3}/{len(pairs):<3} = {right / len(pairs):.0%}")

    print()
    print(classification_report(labels(test), predicted, digits=2, zero_division=0))

    wrong = Counter((t["label"], p) for p, t in zip(predicted, test) if p != t["label"])
    print("most common mistakes (true -> predicted):")
    for (true, pred), n in wrong.most_common(4):
        print(f"  {true} -> {pred}: {n}")

    print()
    print("strongest features:")
    for category in ("refund_status", "warranty_claim", "cancel_or_change"):
        print(f"  {category:<17} {', '.join(top_features(pipeline, category))}")


if __name__ == "__main__":
    main()
