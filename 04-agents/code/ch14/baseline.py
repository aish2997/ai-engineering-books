"""Measure the baseline: where the time goes and where the money goes.

Run from the code/ folder:  python -m ch14.baseline
"""

from collections import defaultdict

from .harness import BASELINE, HEADER, row, run_mix, summarise
from .meter import LARGE, PRICES, PRICES_CHECKED, percentile


def main() -> None:
    results = run_mix(BASELINE)
    print(f"prices: Anthropic API, checked {PRICES_CHECKED}; durations: simulated\n")

    by_kind: dict[str, list] = defaultdict(list)
    for r in results:
        by_kind[r.ticket.id].append(r)
    print(f"{'ticket':<16}{'n':>3}{'model calls':>12}{'tool calls':>11}{'median s':>9}{'slowest s':>10}{'$/ticket':>10}")
    for kind, rs in by_kind.items():
        seconds = [r.trace.seconds for r in rs]
        print(f"{kind:<16}{len(rs):>3}{rs[0].run.model_calls:>12}{len(rs[0].run.steps):>11}"
              f"{percentile(seconds, 50):>9.1f}{max(seconds):>10.1f}{sum(r.trace.cost for r in rs) / len(rs):>10.4f}")
    print()
    print(HEADER)
    print(row(summarise(BASELINE, results)))

    model_s = sum(r.trace.total("model", "seconds") for r in results)
    tool_s = sum(r.trace.total("tool", "seconds") for r in results)
    print(f"\ntime:  model calls {model_s:.0f} s ({model_s / (model_s + tool_s):.0%}), tool calls {tool_s:.0f} s ({tool_s / (model_s + tool_s):.0%})")

    tokens_in = sum(r.trace.total("model", "input_tokens") for r in results)
    tokens_out = sum(r.trace.total("model", "output_tokens") for r in results)
    p = PRICES[LARGE]
    cost_in, cost_out = tokens_in * p.input / 1e6, tokens_out * p.output / 1e6
    print(f"money: input {tokens_in:,} tokens ${cost_in:.2f} ({cost_in / (cost_in + cost_out):.0%}), "
          f"output {tokens_out:,} tokens ${cost_out:.2f} ({cost_out / (cost_in + cost_out):.0%})")

    first_calls = sum(r.trace.spans[0].input_tokens for r in results)
    print(f"       of the input, {first_calls:,} tokens were sent on the first call of a run; "
          f"the other {tokens_in - first_calls:,} ({(tokens_in - first_calls) / tokens_in:.0%}) are re-sent history and prompt")


if __name__ == "__main__":
    main()
