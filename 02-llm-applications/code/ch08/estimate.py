"""Estimate a feature's monthly cost before building it.

Run from the code/ folder:  python -m ch08.estimate
"""

from __future__ import annotations

from dataclasses import dataclass

from ch08.pricing import HAIKU, OPUS, PRICES_CHECKED, SONNET, Price, Usage, cost


@dataclass(frozen=True)
class Scenario:
    name: str
    requests_per_day: int
    stable_tokens: int      # prompt that repeats across requests (instructions, a document)
    variable_tokens: int    # prompt that differs every request
    output_tokens: int
    hit_rate: float         # share of requests that find the stable part in the cache
    calls_per_request: float = 1.0  # retries, repair loops and tool round trips multiply the bill


def monthly(s: Scenario, price: Price, cached: bool = True, days: int = 30) -> float:
    calls = s.requests_per_day * s.calls_per_request * days
    if cached:
        usage = Usage(input=round(calls * s.variable_tokens), output=round(calls * s.output_tokens),
                      cache_read=round(calls * s.hit_rate * s.stable_tokens),
                      cache_write_5m=round(calls * (1 - s.hit_rate) * s.stable_tokens))
    else:
        usage = Usage(input=round(calls * (s.stable_tokens + s.variable_tokens)), output=round(calls * s.output_tokens))
    return cost(usage, price)


SCENARIOS = [
    Scenario("low", requests_per_day=500, stable_tokens=6_000, variable_tokens=800, output_tokens=300, hit_rate=0.8),
    Scenario("expected", requests_per_day=2_000, stable_tokens=6_000, variable_tokens=1_200, output_tokens=450, hit_rate=0.7,
             calls_per_request=1.1),
    Scenario("high", requests_per_day=8_000, stable_tokens=6_000, variable_tokens=2_500, output_tokens=800, hit_rate=0.5,
             calls_per_request=1.3),
]


def main() -> None:
    print(f"Earnings-call Q&A widget, dollars per month (prices checked {PRICES_CHECKED})\n")
    print(f"{'scenario':<10}{'requests/day':>13}" + "".join(f"{p.model:>20}" for p in (OPUS, SONNET, HAIKU)))
    for s in SCENARIOS:
        print(f"{s.name:<10}{s.requests_per_day:>13,}" + "".join(f"{monthly(s, p):>20,.0f}" for p in (OPUS, SONNET, HAIKU)))
    s = SCENARIOS[1]
    print(f"\nexpected scenario on {OPUS.model}: ${monthly(s, OPUS, cached=False):,.0f} without caching, "
          f"${monthly(s, OPUS):,.0f} with it, ${monthly(s, OPUS) / (s.requests_per_day * 30):.4f} per request")


if __name__ == "__main__":
    main()
