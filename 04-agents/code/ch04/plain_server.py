"""An MCP server written by hand: JSON-RPC 2.0 messages, one per line, over stdin and stdout.

    python -m ch04.plain_server        (it then waits for requests on stdin)

It implements just enough of protocol revision 2026-07-28 to be useful:
`server/discover`, `tools/list` and `tools/call`. `ch04/server.py` is the same
server written with the official SDK.
"""

from __future__ import annotations

import json
import sys
from typing import Any

from ch04 import kvartal_data as data

VERSION = "2026-07-28"
META = "io.modelcontextprotocol/"
SERVER_INFO = {META + "serverInfo": {"name": "kvartal-plain", "version": "0.1.0"}}

TOOLS: list[dict[str, Any]] = [
    {
        "name": "search_filings",
        "description": "Search passages from earnings calls and 10-Q filings by keyword. Returns up to `limit` passages with their filing id.",
        "inputSchema": {"type": "object", "additionalProperties": False, "required": ["query"], "properties": {
            "query": {"type": "string", "description": "Words to look for, for example 'gross margin decline'."},
            "ticker": {"type": "string", "enum": list(data.COMPANIES)},
            "period": {"type": "string", "enum": data.PERIODS},
            "limit": {"type": "integer", "description": "Maximum passages to return; default 3."}}},
        "annotations": {"readOnlyHint": True},
    },
    {
        "name": "get_metric",
        "description": "Get one reported financial metric for one company and one quarter.",
        "inputSchema": {"type": "object", "additionalProperties": False, "required": ["ticker", "metric", "period"], "properties": {
            "ticker": {"type": "string", "enum": list(data.COMPANIES)},
            "metric": {"type": "string", "enum": list(data.UNITS)},
            "period": {"type": "string", "description": "A quarter such as 2026-Q3."}}},
        "annotations": {"readOnlyHint": True},
    },
]


class RpcError(Exception):
    def __init__(self, code: int, message: str, data: Any = None) -> None:
        self.code, self.message, self.data = code, message, data


def call_tool(name: str, args: dict[str, Any]) -> dict[str, Any]:
    if name == "search_filings":
        value: Any = {"passages": data.search(**args)}
    elif name == "get_metric":
        try:
            value = data.metric(args["ticker"], args["metric"], args["period"])
        except (KeyError, ValueError) as exc:
            # A failure the model can fix is a *result* with isError, not a protocol error.
            return {"content": [{"type": "text", "text": str(exc)}], "isError": True}
    else:
        raise RpcError(-32602, f"Unknown tool: {name}")
    return {"content": [{"type": "text", "text": json.dumps(value)}], "structuredContent": value, "isError": False}


def handle(method: str, params: dict[str, Any]) -> dict[str, Any]:
    meta = params.get("_meta") or {}
    if META + "protocolVersion" not in meta:
        raise RpcError(-32602, f"params._meta must carry {META}protocolVersion")
    if meta[META + "protocolVersion"] != VERSION:
        raise RpcError(-32022, "Unsupported protocol version", {"supported": [VERSION], "requested": meta[META + "protocolVersion"]})
    if method == "server/discover":
        return {"supportedVersions": [VERSION], "capabilities": {"tools": {}},
                "instructions": "Financial data for four fictional companies.", "ttlMs": 0, "cacheScope": "public"}
    if method == "tools/list":
        return {"tools": TOOLS, "ttlMs": 0, "cacheScope": "public"}
    if method == "tools/call":
        return call_tool(params["name"], params.get("arguments") or {})
    raise RpcError(-32601, f"Method not found: {method}")


def main() -> None:
    for line in sys.stdin:  # one JSON-RPC message per line
        if not line.strip():
            continue
        message = json.loads(line)
        if "id" not in message:  # a notification: nothing to answer
            continue
        try:
            result = handle(message["method"], message.get("params") or {})
            reply = {"jsonrpc": "2.0", "id": message["id"], "result": {"resultType": "complete", **result, "_meta": SERVER_INFO}}
        except RpcError as exc:
            error = {"code": exc.code, "message": exc.message, **({"data": exc.data} if exc.data else {})}
            reply = {"jsonrpc": "2.0", "id": message["id"], "error": error}
        sys.stdout.write(json.dumps(reply) + "\n")  # stdout carries protocol messages only
        sys.stdout.flush()
        print(f"handled {message['method']}", file=sys.stderr)  # logs go to stderr


if __name__ == "__main__":
    main()
