"""Kvartal's own agent, using its MCP server's tools through the chapter-2 loop.

    python -m ch04.agent
"""

from __future__ import annotations

import json
import sys
from typing import Sequence

from mcp import StdioServerParameters

from agentkit import print_run, run_agent
from common import Message, ScriptedModel, call, get_model

from ch04.toolbox import McpToolbox

SYSTEM = """You are Kvartal's research assistant. Answer questions about the companies Kvartal covers.
Use the tools for every figure and every statement about what management said. Cite the filing_id of each passage you rely on."""

TASK = "How did Nordvik's gross margin change from Q2 to Q3 2026, and what did management say was behind it?"


def policy(messages: Sequence[Message], system: str, tools: Sequence[dict]) -> object:
    """Scripted: two metric lookups in one turn, then a search, then an answer built from the results."""
    results = [m for m in messages if m["role"] == "tool"]
    if not results:
        return [call("get_metric", ticker="NVK", metric="gross_margin", period="2026-Q2"),
                call("get_metric", ticker="NVK", metric="gross_margin", period="2026-Q3")]
    if len(results) == 2:
        return call("search_filings", query="gross margin decline", ticker="NVK", period="2026-Q3", limit=2)
    q2, q3 = (json.loads(m["content"])["value"] for m in results[:2])
    passages = json.loads(results[2]["content"])["passages"]
    ids = ", ".join(p["filing_id"] for p in passages)
    return (f"Nordvik's gross margin fell from {q2} percent in Q2 2026 to {q3} percent in Q3 2026, a drop of {q2 - q3:.1f} points. "
            f"Management attributed almost all of it to the cloud migration: hosted customers are being moved to a new region and two "
            f"environments are running in parallel, which added third-party hosting fees. The CFO expects the duplicate cost to end in "
            f"the first quarter of 2027. Sources: {ids}.")


def main() -> None:
    server = StdioServerParameters(command=sys.executable, args=["-m", "ch04.server"])
    with McpToolbox(server) as box:
        tools = box.tools()
        print("tools from the server:", [t.name for t in tools])
        run = run_agent(get_model(ScriptedModel(policy)), tools, TASK, system=SYSTEM)
        print_run(run, width=170)


if __name__ == "__main__":
    main()
