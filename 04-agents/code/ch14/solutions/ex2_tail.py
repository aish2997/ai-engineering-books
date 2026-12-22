"""Exercise 2: what is in the slowest runs of the final configuration?

Run from the code/ folder:  python -m ch14.solutions.ex2_tail
"""

from ch14.harness import FINAL, run_mix
from ch14.meter import TOOL_SECONDS


def main() -> None:
    results = sorted(run_mix(FINAL), key=lambda r: r.trace.seconds, reverse=True)
    print("slowest five runs and their slowest span")
    for r in results[:5]:
        worst = max(r.trace.spans, key=lambda s: s.seconds)
        print(f"  {r.trace.name:<20}{r.trace.seconds:>6.1f} s   slowest span: {worst.kind} {worst.name} {worst.seconds:.1f} s")

    slow = [(r.trace.name, s) for r in results for s in r.trace.spans
            if s.kind == "tool" and s.seconds > 3 * TOOL_SECONDS[s.name]]
    print(f"\ntool calls more than 3x their usual time: {len(slow)}")
    for name, s in slow:
        print(f"  {name:<20}{s.name:<16}{s.seconds:.1f} s (usual {TOOL_SECONDS[s.name]} s)")
    print("\nThe tail is made of two things: complex tickets, which still use the large model, and the")
    print("occasional slow tool call. No model lever touches the second. A timeout on the tool call with")
    print("one retry (safe for reads; for the refund only with an idempotency key, chapter 10) would.")


if __name__ == "__main__":
    main()
