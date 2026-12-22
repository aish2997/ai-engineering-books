"""Exercise 4: run the tool calls of one turn at the same time, keeping their order.

Run from the code/ folder:  python -m ch05.solutions.ex4_concurrent
"""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor

from common import Message, ToolCall, call

from ..orders import lookup_order
from ..tools import LOOKUP_ORDER, OrderArgs, Tool, execute


def slow_lookup(order_id: str) -> dict:
    time.sleep(0.2)  # stands in for a database or network call
    return lookup_order(order_id)


REGISTRY = {"lookup_order": Tool(LOOKUP_ORDER, OrderArgs, slow_lookup)}


def execute_all(calls: list[ToolCall]) -> list[Message]:
    """Results come back in the order of `calls`, whichever finishes first."""
    with ThreadPoolExecutor(max_workers=8) as pool:
        return list(pool.map(lambda tc: execute(tc, REGISTRY), calls))


def main() -> None:
    calls = [call("lookup_order", order_id=i) for i in ("A-1001", "A-1002", "A-1004")]
    for n, tc in enumerate(calls, 1):
        tc.id = f"call_{n}"

    start = time.perf_counter()
    one_by_one = [execute(tc, REGISTRY) for tc in calls]
    serial = time.perf_counter() - start

    start = time.perf_counter()
    together = execute_all(calls)
    parallel = time.perf_counter() - start

    print(f"one at a time: {serial:.1f}s   together: {parallel:.1f}s")
    print("same results in the same order:", one_by_one == together)
    print("order of results:", [m["tool_call_id"] for m in together])


if __name__ == "__main__":
    main()
