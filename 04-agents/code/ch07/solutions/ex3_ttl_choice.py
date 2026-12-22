"""Exercise 3: 5-minute or 1-hour cache writes for a run with a long pause?

Run from the code/ folder:  python -m ch07.solutions.ex3_ttl_choice
"""

from __future__ import annotations

from dataclasses import replace

from ..caching import OPUS_5_5, input_cost, replay
from ..fixes import CONFIGS, run_config


def main() -> None:
    requests = [record.blocks for record in run_config(CONFIGS[1]).out.calls]
    one_hour = replace(OPUS_5_5, write=2.0)  # a 1-hour write costs 2x the input price
    print(f"{'pauses of 10 minutes':>22} {'5-minute TTL':>14} {'1-hour TTL':>12}")
    for pause_count in (0, 1, 2, 4, 8):
        pauses = {5 * (i + 1): 600.0 for i in range(pause_count)}  # before requests 5, 10, 15, ...
        short = input_cost(replay(requests, pauses=pauses, ttl_seconds=300), OPUS_5_5)
        long = input_cost(replay(requests, pauses=pauses, ttl_seconds=3600), one_hour)
        print(f"{pause_count:>22} ${short:>13.3f} ${long:>11.3f}")
    print("\nWith no gaps over five minutes the 1-hour TTL only makes every write dearer.")
    print("Each pause costs the 5-minute cache one full rewrite of the prefix; enough of them and the 1-hour TTL wins.")


if __name__ == "__main__":
    main()
