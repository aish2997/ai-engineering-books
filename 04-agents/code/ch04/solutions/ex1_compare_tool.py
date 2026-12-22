"""Exercise 1: add a `compare_metric` tool, so one call answers "how did X change between two quarters".

    python -m ch04.solutions.ex1_compare_tool
"""

from __future__ import annotations

import asyncio
from typing import Any, Literal

from mcp import Client
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations

from ch04 import kvartal_data as data
from ch04.server import Period, Ticker, build_server

mcp = build_server()


@mcp.tool(annotations=ToolAnnotations(read_only_hint=True))
def compare_metric(ticker: Ticker, metric: Literal["revenue", "gross_margin", "operating_margin", "free_cash_flow"],
                   from_period: Period, to_period: Period) -> dict[str, Any]:
    """Compare one metric for one company between two quarters.

    Returns both values and the change. For margins the change is in percentage points;
    for revenue and free cash flow it is in USD million, with the percent change as well.
    """
    try:
        a, b = data.metric(ticker, metric, from_period), data.metric(ticker, metric, to_period)
    except ValueError as exc:
        raise ToolError(str(exc)) from None
    out: dict[str, Any] = {"ticker": ticker, "metric": metric, "from": {"period": from_period, "value": a["value"]},
                           "to": {"period": to_period, "value": b["value"]}, "change": round(b["value"] - a["value"], 2)}
    if a["unit"] == "percent":
        out["change_unit"] = "percentage points"
    else:
        out["change_unit"] = a["unit"]
        out["change_percent"] = round((b["value"] - a["value"]) / abs(a["value"]) * 100, 1)
    return out


async def main() -> None:
    async with Client(mcp) as client:
        print([t.name for t in (await client.list_tools()).tools])
        for args in ({"ticker": "NVK", "metric": "gross_margin", "from_period": "2026-Q2", "to_period": "2026-Q3"},
                     {"ticker": "BWE", "metric": "revenue", "from_period": "2026-Q1", "to_period": "2026-Q2"}):
            print((await client.call_tool("compare_metric", args)).structured_content)


if __name__ == "__main__":
    asyncio.run(main())
