"""Exercise 3: how the sampling rate changes what a drift check can see.

Run from the code/ folder:  python -m ch13.solutions.ex3_sample_rate
"""

from ch13.online_scoring import score_sample
from ch13.simulate import generate

SCORER = "answers_question"


def main() -> None:
    log = generate(days=14, seed=11, experiment=None, drift_from_day=10)
    print(f"{'rate':<6}{'scored/day':>11}{'days 1-9 (min-max)':>21}{'days 10-14 (min-max)':>23}  separated")
    for rate in (0.01, 0.05, 0.20, 1.00):
        run = score_sample(log, rate=rate, name=f"rate-{rate}")
        daily = [run.mean(SCORER, f"day-{d:02d}") for d in range(1, 15)]
        normal, drifted = daily[:9], daily[9:]
        print(f"{rate:<6.0%}{len(run.results) / 14:>11.0f}{min(normal):>14.2f}-{max(normal):.2f}"
              f"{min(drifted):>16.2f}-{max(drifted):.2f}  {'yes' if min(normal) > max(drifted) else 'no'}")
    print("'Separated' means every drifted day scores below every normal day.")

if __name__ == "__main__":
    main()
