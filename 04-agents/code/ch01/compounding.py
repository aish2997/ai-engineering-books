"""Compounding error: the chance that every step of a run goes right.

Run from the code/ folder:  python -m ch01.compounding
"""

STEPS = [1, 3, 5, 10, 20, 50]
RATES = [0.99, 0.95, 0.90, 0.80]


def run_success(per_step: float, steps: int) -> float:
    """If each step succeeds independently with probability `per_step`."""
    return per_step**steps


def main() -> None:
    print("per-step   " + "".join(f"{n:>4} steps" for n in STEPS))
    for rate in RATES:
        print(f"  {rate:>4.0%}     " + "".join(f"{run_success(rate, n):>9.0%} " for n in STEPS))


if __name__ == "__main__":
    main()
