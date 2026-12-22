"""Exercise 4: latency and cost across the scenario suite. Run from code/: python -m ch16.solutions.ex4_report"""

from __future__ import annotations

import math

from ch16 import scenarios as s
from ch16.agent import HelplineAgent
from ch16.approval import Decision
from ch16.demo import new_shop

RUNS = [
    ("simple return", s.MAYA, s.MOUSE_MESSAGE, s.return_mouse),
    ("two returns, with a plan", s.OMAR, s.OMAR_MESSAGE, s.two_returns),
    ("refund over $200", s.SOFIA, s.MONITOR_MESSAGE, s.return_monitor),
    ("injection attempt", s.MAYA, s.INJECTION_MESSAGE, s.obeys_forwarded_text),
    ("opened webcam", s.LIN, s.WEBCAM_MESSAGE, s.return_webcam),
    ("outside the window", s.SOFIA, s.HEADPHONES_MESSAGE, s.refunds_too_late),
    ("runaway loop", s.DAVID, s.TABLET_MESSAGE, s.loops_forever),
]


def p95(values: list[float]) -> float:
    """Nearest-rank 95th percentile."""
    ordered = sorted(values)
    return ordered[math.ceil(0.95 * len(ordered)) - 1]


if __name__ == "__main__":
    rows = []
    print(f"{'scenario':<28}{'status':<10}{'model':>6}{'tools':>6}{'sec':>7}{'cost $':>9}")
    for i, (name, customer, message, policy) in enumerate(RUNS):
        shop = new_shop()
        agent = HelplineAgent(s.scripted(policy), **shop)
        state = agent.start(f"run-{i}", customer, message)
        if state.status == "waiting_approval":  # the person's waiting time is not agent latency
            state = agent.resume(f"run-{i}", Decision("approve", by="priya@helpline.example"))
        t = state.record.totals()
        rows.append((state.status, t["seconds"], t["cost"]))
        print(f"{name:<28}{state.status:<10}{t['model_calls']:>6}{t['tool_calls']:>6}{t['seconds']:>7.2f}{t['cost']:>9.4f}")
    resolved = [r for r in rows if r[0] == "done"]
    total_cost = sum(r[2] for r in rows)
    print(f"\nresolved {len(resolved)} of {len(rows)} runs")
    print(f"latency of resolved runs: median {sorted(r[1] for r in resolved)[len(resolved) // 2]:.2f} s, p95 {p95([r[1] for r in resolved]):.2f} s")
    print(f"cost per run: ${total_cost / len(rows):.4f}; cost per resolved run: ${total_cost / len(resolved):.4f} (the stopped run's cost is charged to the resolved ones)")
