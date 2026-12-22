"""Exercise 1: correct a judge-reported pass rate using the judge's measured error rates.

If the true pass rate is p, a judge with true positive rate TPR and true
negative rate TNR reports   observed = p * TPR + (1 - p) * (1 - TNR).
Solve for p:                p = (observed + TNR - 1) / (TPR + TNR - 1).

    python -m ch06.solutions.ex1_correct_pass_rate
"""


def corrected(observed: float, tpr: float, tnr: float) -> float:
    p = (observed + tnr - 1) / (tpr + tnr - 1)
    return min(1.0, max(0.0, p))


if __name__ == "__main__":
    # Rates measured in the chapter, each on all 60 labels; the human-labelled pass rate is 60%.
    for name, observed, tpr, tnr in (
        ("naive judge", 55 / 60, 36 / 36, 5 / 24),
        ("judge v2", 32 / 60, 26 / 36, 18 / 24),
        ("judge v3", 37 / 60, 35 / 36, 22 / 24),
    ):
        print(f"{name:<12} reports {observed:.0%}   corrected {corrected(observed, tpr, tnr):.0%}")
    print("\nA new run where judge v3 reports 80%, using its held-out rates (TPR 92%, TNR 86%):")
    print(f"  corrected estimate {corrected(0.80, 12 / 13, 6 / 7):.0%}")
