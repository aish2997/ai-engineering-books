"""Exercise 2: how small can the window get before a probe fails, with and
without the memory note?

Run from the code/ folder:  python -m ch07.solutions.ex2_window_budgets
"""

from ch07.chat import run_chat
from ch07.strategies import TokenWindow, memory_note_window


def main() -> None:
    print(f"{'budget':>6}  {'window: probes':<28}{'total in':>9}   {'note: probes':<28}{'total in':>9}{'calls':>6}{'overhead':>9}")
    for budget in (150, 300, 600, 1200, 2400, 4800):
        plain = run_chat(TokenWindow(budget))
        strategy = memory_note_window(high=budget, low=budget // 2)
        noted = run_chat(strategy)
        probes = lambda run: " ".join(run.probe(t) for t in (25, 45, 58, 60))
        overhead = strategy.overhead_input + strategy.overhead_output
        print(f"{budget:>6}  {probes(plain):<28}{plain.input_tokens:>9,}   {probes(noted):<28}{noted.input_tokens:>9,}"
              f"{strategy.calls:>6}{overhead:>9,}")


if __name__ == "__main__":
    main()
