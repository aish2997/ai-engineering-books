"""Exercise 4: put two of Helpline's read tools behind an MCP server and use them from the agent loop.

    python -m ch04.solutions.ex4_helpline_server
"""

from __future__ import annotations

from typing import Any, Literal

from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ToolError as McpToolError
from mcp.types import ToolAnnotations

from agentkit import ToolError, print_run, run_agent
from common import ScriptedModel, call, get_model
from worlds.helpline import SYSTEM_PROMPT, HelplineWorld

from ch04.toolbox import McpToolbox


def helpline_server(world: HelplineWorld) -> MCPServer:
    mcp = MCPServer("HelplineReadOnly")
    read_only = ToolAnnotations(read_only_hint=True)

    @mcp.tool(annotations=read_only)
    def lookup_order(order_id: str) -> dict[str, Any]:
        """Get one order: items, status, delivery date, days since delivery, address and total. Order ids look like A-1234."""
        try:
            return world.lookup_order(order_id)
        except ToolError as exc:  # the world's own error text is already written for the model
            raise McpToolError(str(exc)) from None

    @mcp.tool(annotations=read_only)
    def get_policy(topic: Literal["returns", "refunds", "shipping", "warranty", "orders"]) -> str:
        """Get the shop's policy text on one topic."""
        return world.get_policy(topic)

    return mcp


def policy(messages, system, tools):
    results = [m for m in messages if m["role"] == "tool"]
    if not results:
        return call("lookup_order", order_id="1002")
    if len(results) == 1:
        return call("lookup_order", order_id="A-1002")
    if len(results) == 2:
        return call("get_policy", topic="shipping")
    return "Order A-1002 (USB-C hub) has shipped. Standard shipping takes 3-5 business days."


if __name__ == "__main__":
    with McpToolbox(helpline_server(HelplineWorld())) as box:
        run = run_agent(get_model(ScriptedModel(policy)), box.tools(), "Where is order 1002?", system=SYSTEM_PROMPT)
        print_run(run, width=140)
