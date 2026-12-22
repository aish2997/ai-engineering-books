"""Exercise 1: two questions about compounding error.

Run from the code/ folder:  python -m ch01.solutions.ex1_compounding
"""

import math


def steps_until_below(per_step: float, target: float) -> int:
    """The first number of steps at which per_step ** steps drops below target."""
    return math.floor(math.log(target) / math.log(per_step)) + 1


def per_step_needed(run_target: float, steps: int) -> float:
    """The per-step success rate that gives run_target over `steps` steps."""
    return run_target ** (1 / steps)


def main() -> None:
    n = steps_until_below(0.97, 0.5)
    print(f"At 97% per step, a run drops below 50% at {n} steps ({0.97 ** (n - 1):.1%} at {n - 1}, {0.97 ** n:.1%} at {n}).")
    for steps in (5, 10, 20):
        print(f"For a 90% run over {steps} steps, each step must succeed {per_step_needed(0.9, steps):.1%} of the time.")


if __name__ == "__main__":
    main()
