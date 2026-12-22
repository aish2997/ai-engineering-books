"""Replay the 60-turn chat through each history strategy and compare.

Run from the code/ folder:  python -m ch07.compare
"""

from ch07.chat import Run, run_chat
from ch07.strategies import Full, LastMessages, PinnedWindow, TokenWindow, memory_note_window, summary_window

PROBES = [(25, "order@25"), (45, "order@45"), (58, "label@58"), (60, "order@60")]


def row(run: Run, strategy: object) -> str:
    extra = getattr(strategy, "overhead_input", 0) + getattr(strategy, "overhead_output", 0)
    last = f"{run.logs[-1].input_tokens:,}" if not run.error else "-"
    cells = "".join(f"{run.probe(turn):>10}" for turn, _ in PROBES)
    return f"{run.name:<24}{cells}{last:>10}{run.input_tokens:>12,}{extra:>10,}"


def main() -> None:
    strategies = [Full(), LastMessages(21), TokenWindow(), PinnedWindow(), summary_window(), memory_note_window()]
    runs = [(run_chat(s), s) for s in strategies]

    header = "".join(f"{label:>10}" for _, label in PROBES)
    print(f"{'strategy':<24}{header}{'turn 60':>10}{'total in':>12}{'overhead':>10}")
    for run, strategy in runs:
        print(row(run, strategy))
    for run, _ in runs:
        if run.error:
            print(f"\n{run.name} stopped at {run.error}")

    window = runs[2][0]
    print("\nWhat the token window answered:")
    for turn, _ in PROBES:
        print(f"  turn {turn}: {window.logs[turn - 1].reply}")

    for run, strategy in runs[4:]:
        print(f"\n{strategy.heading}  ({strategy.calls} summariser calls)")
        print(strategy.text)


if __name__ == "__main__":
    main()
