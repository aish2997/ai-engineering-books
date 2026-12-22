"""Tests for Kvartal's MCP server, run in-process. From code/: python -m pytest ch04 -q"""

import asyncio

from mcp import Client

from ch04.server import mcp
from ch04.toolbox import McpToolbox, fingerprint


def call(name: str, args: dict):
    async def go():
        async with Client(mcp) as client:  # a server object: no subprocess, no port
            return await client.call_tool(name, args)

    return asyncio.run(go())


def test_metric_lookup_returns_structured_content():
    result = call("get_metric", {"ticker": "HLD", "metric": "gross_margin", "period": "2026-Q3"})
    assert not result.is_error
    assert result.structured_content["value"] == 29.8 and result.structured_content["unit"] == "percent"


def test_unknown_period_is_an_error_the_model_can_fix():
    result = call("get_metric", {"ticker": "HLD", "metric": "gross_margin", "period": "2027-Q1"})
    assert result.is_error and "available periods are" in result.content[0].text


def test_bad_enum_is_rejected_before_the_function_runs():
    result = call("get_metric", {"ticker": "XXX", "metric": "gross_margin", "period": "2026-Q3"})
    assert result.is_error and "NVK" in result.content[0].text


def test_search_respects_filters_and_limit():
    passages = call("search_filings", {"query": "gross margin", "ticker": "CST", "limit": 1}).structured_content["passages"]
    assert [p["filing_id"] for p in passages] == ["CST-2026Q3-call-03"]


def test_toolbox_allowlist_and_pinning():
    with McpToolbox(mcp, allow={"get_metric"}) as box:
        tools = box.tools()
        assert [t.name for t in tools] == ["get_metric"]
        pin = fingerprint(tools[0].name, tools[0].description, tools[0].input_schema)
    with McpToolbox(mcp, pinned={"get_metric": pin, "search_filings": "000000000000"}) as box:
        assert [t.name for t in box.tools()] == ["get_metric"] and box.rejected == ["search_filings"]
