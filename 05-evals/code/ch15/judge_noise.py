"""A noisy judge is a noisy measuring instrument: it biases the rate and widens the interval.

Run with `python -m ch15.judge_noise`.
"""

import random
from statistics import mean, pstdev

TRUE_RATE, N = 0.80, 200
TPR, FPR = 0.90, 0.15      # judge passes 90% of good answers and 15% of bad ones
CALIBRATION = 100          # human-labelled answers used to estimate TPR and FPR


def corrected(observed: float, tpr: float, fpr: float) -> float:
    """Undo the judge's known error rates to estimate the true pass rate."""
    return (observed - fpr) / (tpr - fpr)


def one_eval(rng: random.Random) -> tuple[float, float, float, float]:
    truth = [rng.random() < TRUE_RATE for _ in range(N)]
    verdicts = [rng.random() < (TPR if good else FPR) for good in truth]
    observed = mean(verdicts)
    # Estimate the judge's error rates from a separate human-labelled sample.
    good, bad = round(CALIBRATION * TRUE_RATE), round(CALIBRATION * (1 - TRUE_RATE))
    tpr_hat = mean(rng.random() < TPR for _ in range(good))
    fpr_hat = mean(rng.random() < FPR for _ in range(bad))
    return mean(truth), observed, corrected(observed, TPR, FPR), corrected(observed, tpr_hat, fpr_hat)


if __name__ == "__main__":
    rng = random.Random(15)
    results = list(zip(*(one_eval(rng) for _ in range(5000))))
    labels = ["human labels (no judge error)", "judge verdicts, used as they are",
              "judge, corrected with exact error rates", f"judge, corrected with rates from {CALIBRATION} labels"]
    print(f"True pass rate {TRUE_RATE:.0%}, {N} cases, 5,000 simulated evals\n")
    print(f"{'measurement':<42}{'average':>9}{'95% margin':>12}")
    for label, values in zip(labels, results):
        print(f"{label:<42}{mean(values):>9.1%}{'±' + format(1.96 * pstdev(values) * 100, '.1f'):>12}")
