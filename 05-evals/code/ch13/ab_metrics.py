"""Read an A/B test out of the production log: one primary metric, several guardrails.

Run from the code/ folder:  python -m ch13.ab_metrics
"""

from __future__ import annotations

import random
from collections import defaultdict

from ch13.simulate import generate

VARIANTS = ["control", "treatment"]


def percentile(values: list[float], p: float) -> float:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(p * len(ordered)))]


def primary(traces: list[dict]) -> float:
    """Share of questions answered without a follow-up question."""
    return sum(not t["followup"] for t in traces) / len(traces)


def guardrails(traces: list[dict]) -> dict[str, float]:
    latencies = [t["latency_ms"] for t in traces]
    return {
        "latency p50 (ms)": percentile(latencies, 0.50),
        "latency p95 (ms)": percentile(latencies, 0.95),
        "cost per question ($)": sum(t["cost_usd"] for t in traces) / len(traces),
        "thumbs-down per 1,000": 1000 * sum(t["thumbs"] == "down" for t in traces) / len(traces),
    }


def by_variant(log: list[dict]) -> dict[str, list[dict]]:
    groups: dict[str, list[dict]] = defaultdict(list)
    for t in log:
        groups[t["variant"]].append(t)
    return groups


def shuffled_differences(log: list[dict], rounds: int = 500, seed: int = 1) -> list[float]:
    """What the difference looks like when there is no real difference.

    Shuffle which users are called "treatment", keeping each user's questions
    together, and measure the gap again. Do it many times. The spread of
    these gaps is the noise the real gap has to stand out from.
    """
    rng = random.Random(seed)
    per_user: dict[str, list[dict]] = defaultdict(list)
    for t in log:
        per_user[t["user_id"]].append(t)
    users = sorted(per_user)
    n_treatment = len({t["user_id"] for t in log if t["variant"] == "treatment"})
    gaps = []
    for _ in range(rounds):
        rng.shuffle(users)
        fake_t = [t for u in users[:n_treatment] for t in per_user[u]]
        fake_c = [t for u in users[n_treatment:] for t in per_user[u]]
        gaps.append(primary(fake_t) - primary(fake_c))
    return gaps


def main() -> None:
    log = generate()
    groups = by_variant(log)

    print(f"{'':<26}{'control':>10}{'treatment':>11}{'change':>10}")
    users = {v: len({t['user_id'] for t in groups[v]}) for v in VARIANTS}
    print(f"{'users':<26}{users['control']:>10}{users['treatment']:>11}")
    print(f"{'questions':<26}{len(groups['control']):>10}{len(groups['treatment']):>11}")

    p = {v: primary(groups[v]) for v in VARIANTS}
    gap = p["treatment"] - p["control"]
    print(f"\n{'PRIMARY answered w/o follow-up':<26}{p['control']:>6.3f}{p['treatment']:>11.3f}{gap * 100:>+8.1f} pt")

    gaps = sorted(abs(g) for g in shuffled_differences(log))
    noise = gaps[int(0.95 * len(gaps))]
    print(f"  with shuffled labels, 95% of gaps are within +/-{noise * 100:.1f} pt")
    print(f"  verdict: {'a real difference' if abs(gap) > noise else 'no detectable difference'}")

    print("\nGUARDRAILS")
    g = {v: guardrails(groups[v]) for v in VARIANTS}
    for name in g["control"]:
        c, t = g["control"][name], g["treatment"][name]
        fmt = ".4f" if "cost" in name else ".1f" if "thumbs" in name else ".0f"
        print(f"{name:<26}{c:>10{fmt}}{t:>11{fmt}}{(t - c) / c * 100:>+9.0f}%")

    print("\nPRIMARY BY QUESTION TYPE")
    for kind in ("single", "multi"):
        rows = {v: [t for t in groups[v] if t["question_type"] == kind] for v in VARIANTS}
        share = sum(len(r) for r in rows.values()) / len(log)
        c, t = primary(rows["control"]), primary(rows["treatment"])
        print(f"{kind + '-document':<18}{share:>6.1%} of traffic{c:>8.3f}{t:>8.3f}{(t - c) * 100:>+8.1f} pt")


if __name__ == "__main__":
    main()
