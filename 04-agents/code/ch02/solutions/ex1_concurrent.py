"""Exercise 1: run the tool calls of one turn at the same time.

Run from the code/ folder:  python -m ch02.solutions.ex1_concurrent
"""

import time
from concurrent.futures import ThreadPoolExecutor

from agentkit import Tool, execute, tool
from common import ToolCall, call


def execute_all(tools: dict[str, Tool], calls: list[ToolCall]) -> list[tuple[str, bool]]:
    """Results come back in the order of `calls`, whichever finishes first.
    Only safe when the calls do not depend on each other; a model that asks
    for them in one turn is saying they do not."""
    with ThreadPoolExecutor(max_workers=8) as pool:
        return list(pool.map(lambda tc: execute(tools, tc), calls))


@tool
def slow_lookup(order_id: str) -> str:
    """Look an order up in a slow system."""
    time.sleep(0.2)
    if order_id == "A-9999":
        raise ValueError("backend exploded")
    return f"{order_id}: shipped"


def main() -> None:
    tools = {slow_lookup.name: slow_lookup}
    calls = [call("slow_lookup", order_id=i) for i in ("A-1001", "A-9999", "A-1003", "A-1004")]

    start = time.perf_counter()
    one_by_one = [execute(tools, tc) for tc in calls]
    sequential = time.perf_counter() - start

    start = time.perf_counter()
    together = execute_all(tools, calls)
    concurrent = time.perf_counter() - start

    for tc, (result, is_error) in zip(calls, together):
        print(f"{tc.args['order_id']}: {'error' if is_error else 'ok'}: {result}")
    print("same results in the same order:", together == one_by_one)
    print("concurrent run at least twice as fast:", concurrent * 2 < sequential)


if __name__ == "__main__":
    main()
