"""Exercise 2: choose the threshold for a 1% error target on a finer grid.

python -m ch12.solutions.ex2_threshold_target
"""

from __future__ import annotations

from ..data import load_tickets, split
from ..routers import train_pipeline
from ..threshold import confident_predictions


def stats(predictions, threshold: float) -> tuple[int, int]:
    kept = [(p, t) for p, c, t in predictions if c >= threshold]
    return len(kept), sum(p != t["label"] for p, t in kept)


def main() -> None:
    train, validation, test = split(load_tickets())
    pipeline = train_pipeline(train)
    on_validation = confident_predictions(pipeline, validation)
    on_test = confident_predictions(pipeline, test)

    grid = [round(0.50 + 0.02 * i, 2) for i in range(25)]
    chosen = next(t for t in grid if stats(on_validation, t)[1] <= 0.01 * stats(on_validation, t)[0])
    kept, errors = stats(on_validation, chosen)
    print(f"lowest threshold with at most 1% errors on validation: {chosen}")
    print(f"  validation: kept {kept}/{len(validation)}, errors {errors}")
    kept, errors = stats(on_test, chosen)
    print(f"  test:       kept {kept}/{len(test)}, errors {errors} ({errors / kept:.1%})")
    print("One error among about 145 kept tickets is thin evidence: the true error rate could")
    print("plausibly be anywhere from well under 1% to about 4%. Re-check on a larger sample")
    print("of production tickets before promising 1% to anyone.")


if __name__ == "__main__":
    main()
