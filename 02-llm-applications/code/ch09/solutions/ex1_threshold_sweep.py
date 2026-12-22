"""Exercise 1: sweep the cascade's confidence threshold.

Run from code/: python -m ch09.solutions.ex1_threshold_sweep
"""

from ch09.report import at_traffic_mix, score
from ch09.routing import cascade
from ch09.tiers import large, load_tickets, small


def main() -> None:
    tickets = load_tickets()
    cheap, strong = small(), large()
    print(f"{'threshold':>9}{'escalated':>11}{'correct':>9}{'$/1,000':>9}{'p95 s':>7}{'$/day at mix':>14}")
    for threshold in (0.0, 0.50, 0.60, 0.70, 0.80, 0.90, 0.95, 1.01):
        results = [cascade(t, cheap, strong, threshold) for t in tickets]
        s = score("cascade", tickets, results)
        escalated = sum(">" in r.path for r in results)
        _, per_day, _ = at_traffic_mix(tickets, results)
        print(f"{threshold:>9.2f}{escalated:>8}/{len(tickets)}{s.correct:>6}/{s.total}{s.cost_per_1000:>9.2f}{s.p95_latency:>7.2f}{per_day:>14.0f}")
    print("\nA threshold of 0.00 still escalates T40: its label was not in the list, so there was no answer to keep.")
    print("Above 0.93 the two confidently wrong tickets (T30, T38) are caught, at the price of escalating most traffic.")


if __name__ == "__main__":
    main()
