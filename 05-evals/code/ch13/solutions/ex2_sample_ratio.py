"""Exercise 2: a sample ratio mismatch check. Run before reading any metric.

If a 50/50 experiment has ended up 53/47, assignment or logging is broken and
the comparison cannot be trusted. The check is done on users, the unit of
randomisation. The threshold uses the binomial noise that chapter 15 explains.

Run from the code/ folder:  python -m ch13.solutions.ex2_sample_ratio
"""

import math

from ch13.simulate import generate


def check(n_control: int, n_treatment: int, expected_share: float = 0.5) -> tuple[float, bool]:
    n = n_control + n_treatment
    noise = math.sqrt(expected_share * (1 - expected_share) / n)
    share = n_treatment / n
    return share, abs(share - expected_share) <= 3 * noise  # 3x: this alarm should be rare


def main() -> None:
    log = generate()
    users = {v: len({t["user_id"] for t in log if t["variant"] == v}) for v in ("control", "treatment")}
    share, ok = check(users["control"], users["treatment"])
    print(f"healthy log:  {users}  treatment share {share:.3f}  {'ok' if ok else 'MISMATCH'}")

    # Break the logging: traces slower than 4 seconds time out and are never written.
    broken = [t for t in log if t["latency_ms"] < 4000]
    users = {v: len({t["user_id"] for t in broken if t["variant"] == v}) for v in ("control", "treatment")}
    questions = {v: sum(t["variant"] == v for t in broken) for v in ("control", "treatment")}
    share, ok = check(questions["control"], questions["treatment"])
    print(f"broken log:   questions {questions}  treatment share {share:.3f}  {'ok' if ok else 'MISMATCH'}")
    print("The slow pipeline lost more traces, so its surviving traces look better than it is.")


if __name__ == "__main__":
    main()
