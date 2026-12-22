"""Print one run as a trace: a timeline of timed, costed spans.

Run from the code/ folder:  python -m ch14.trace_view            (baseline)
                            python -m ch14.trace_view final      (all levers applied)
"""

import sys

from .harness import BASELINE, FINAL, Result, run_ticket
from .meter import PromptCache
from .tickets import TICKETS


def print_trace(result: Result, width: int = 36) -> None:
    trace = result.trace
    scale = width / trace.seconds
    print(f"trace: {trace.name}   {trace.seconds:.1f} s   ${trace.cost:.4f}   resolved: {result.resolved}")
    print(f"  {'span':<41}{'start':>6}{'secs':>6}  {'in':>5}{'cached':>7}{'out':>5}{'$':>8}  timeline")
    for s in trace.spans:
        label = f"model {s.name.removeprefix('claude-')}: {s.note}" if s.kind == "model" else f"  tool {s.name}"
        bar = " " * int(s.start * scale) + "#" * max(1, round(s.seconds * scale))
        tokens = f"{s.input_tokens:>5}{s.cached_tokens:>7}{s.output_tokens:>5}{s.cost:>8.4f}" if s.kind == "model" else " " * 25
        print(f"  {label[:40]:<41}{s.start:>6.1f}{s.seconds:>6.1f}  {tokens}  {bar}")
    print(f"  first text shown to the customer at {trace.first_text:.1f} s")


def main() -> None:
    cfg = FINAL if sys.argv[1:] == ["final"] else BASELINE
    ticket = next(t for t in TICKETS if t.id == "two-items")
    cache = PromptCache()
    run_ticket(ticket, cfg, 0, cache)  # an earlier ticket, so that the cache is warm if caching is on
    print(f"configuration: {cfg.name}")
    print_trace(run_ticket(ticket, cfg, 3, cache))


if __name__ == "__main__":
    main()
