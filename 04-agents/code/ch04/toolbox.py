"""Wire an MCP server's tools into the book's agent loop.

The SDK's client is asynchronous; `run_agent` from chapter 2 is not. `McpToolbox`
keeps one client open on a background event loop and hands the agent ordinary
`Tool` objects whose function forwards the call to the server.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any

from anyio.from_thread import start_blocking_portal
from mcp import Client

from agentkit import Tool, ToolError


def fingerprint(name: str, description: str, schema: dict[str, Any]) -> str:
    """A short hash of everything about a tool that the model reads."""
    blob = json.dumps({"name": name, "description": description, "schema": schema}, sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()[:12]


class McpToolbox:
    """`with McpToolbox(server) as box: run_agent(model, box.tools(), ...)`

    `server` is anything `mcp.Client` accepts: a URL, `StdioServerParameters`, or a server object.
    `allow` limits the agent to the named tools. `pinned` maps tool names to the fingerprint that
    was approved in review; a tool whose definition has changed since then is not loaded.
    """

    def __init__(self, server: Any, prefix: str = "", allow: set[str] | None = None, pinned: dict[str, str] | None = None) -> None:
        self.server, self.prefix, self.allow, self.pinned = server, prefix, allow, pinned
        self.rejected: list[str] = []

    def __enter__(self) -> "McpToolbox":
        self._portal_cm = start_blocking_portal()
        self._portal = self._portal_cm.__enter__()
        self._client_cm = self._portal.wrap_async_context_manager(Client(self.server))
        self.client = self._client_cm.__enter__()
        return self

    def __exit__(self, *exc: Any) -> None:
        self._client_cm.__exit__(*exc)
        self._portal_cm.__exit__(*exc)

    def tools(self) -> list[Tool]:
        listed = self._portal.call(self.client.list_tools)
        out: list[Tool] = []
        for t in listed.tools:
            if self.allow is not None and t.name not in self.allow:
                continue
            if self.pinned is not None and self.pinned.get(t.name) != fingerprint(t.name, t.description or "", t.input_schema):
                self.rejected.append(t.name)
                continue
            out.append(Tool(self.prefix + t.name, t.description or "", t.input_schema, self._caller(t.name)))
        return out

    def _caller(self, name: str):
        def call_tool(**args: Any) -> str:
            result = self._portal.call(self.client.call_tool, name, args)
            text = "\n".join(block.text for block in result.content if block.type == "text")
            if result.is_error:
                raise ToolError(text)  # becomes an error result the model can read
            return json.dumps(result.structured_content) if result.structured_content is not None else text

        return call_tool
