"""The same server over streamable HTTP: raw requests first, then the SDK client.

    python -m ch04.http_demo           # no authorisation
    python -m ch04.http_demo auth      # the server demands a bearer token

The script starts `python -m ch04.server --http` as a separate process on
127.0.0.1:8931, talks to it, and stops it.
"""

from __future__ import annotations

import asyncio
import json
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from typing import Any

from mcp import Client

from ch04.auth import DEMO_TOKEN
from ch04.server import PORT, URL

META = "io.modelcontextprotocol/"
ENVELOPE = {META + "protocolVersion": "2026-07-28", META + "clientInfo": {"name": "http-demo", "version": "0.1.0"}, META + "clientCapabilities": {}}


def post(method: str, params: dict[str, Any], token: str | None = None, name_header: str | None = None) -> None:
    """One JSON-RPC request is one HTTP POST. Print what came back."""
    body = {"jsonrpc": "2.0", "id": 1, "method": method, "params": {**params, "_meta": ENVELOPE}}
    headers = {
        "Content-Type": "application/json",
        "Accept": "application/json, text/event-stream",
        "MCP-Protocol-Version": "2026-07-28",  # must match the version in the body
        "Mcp-Method": method,  # lets a gateway route or rate-limit without parsing the body
    }
    if "name" in params:
        headers["Mcp-Name"] = name_header or params["name"]
    if token:
        headers["Authorization"] = f"Bearer {token}"
    request = urllib.request.Request(URL, data=json.dumps(body).encode(), headers=headers, method="POST")
    print(f"POST /mcp  Mcp-Method: {method}" + (f"  Mcp-Name: {headers['Mcp-Name']}" if "name" in params else "")
          + ("  Authorization: Bearer <token>" if token else ""))
    try:
        with urllib.request.urlopen(request) as response:
            show(response.status, response.headers, response.read().decode())
    except urllib.error.HTTPError as err:
        show(err.code, err.headers, err.read().decode())


def show(status: int, headers: Any, text: str) -> None:
    print(f"  {status}  Content-Type: {headers.get('Content-Type')}")
    if headers.get("WWW-Authenticate"):
        print(f"  WWW-Authenticate: {headers['WWW-Authenticate']}")
    for line in text.strip().splitlines():
        if line.strip():
            print("  " + (line if len(line) <= 250 else line[:250] + " ..."))


def get(path: str) -> None:
    with urllib.request.urlopen(f"http://127.0.0.1:{PORT}{path}") as response:
        print(f"GET {path}\n  {response.status}  {response.read().decode()}")


def wait_for_port(timeout: float = 15.0) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        with socket.socket() as s:
            if s.connect_ex(("127.0.0.1", PORT)) == 0:
                return
        time.sleep(0.2)
    raise RuntimeError("server did not start")


async def sdk_client() -> None:
    async with Client(URL) as client:  # a URL instead of a command: nothing else changes
        result = await client.call_tool("search_filings", {"query": "free cash flow positive", "ticker": "BWE", "limit": 1})
        passage = result.structured_content["passages"][0]
        print(f"SDK client over HTTP, protocol {client.protocol_version} -> {passage['filing_id']}: {passage['text'][:90]}...")


def main() -> None:
    with_auth = sys.argv[1:] == ["auth"]
    args = [sys.executable, "-m", "ch04.server", "--http"] + (["--auth"] if with_auth else [])
    server = subprocess.Popen(args, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        wait_for_port()
        call = {"name": "get_metric", "arguments": {"ticker": "BWE", "metric": "free_cash_flow", "period": "2026-Q3"}}
        if with_auth:
            post("tools/call", call)  # no token
            get("/.well-known/oauth-protected-resource/mcp")
            post("tools/call", call, token="a-token-for-some-other-service")
            post("tools/call", call, token=DEMO_TOKEN)
        else:
            post("tools/call", call)
            post("tools/call", call, name_header="search_filings")  # header and body disagree
            asyncio.run(sdk_client())
    finally:
        server.terminate()
        server.wait(timeout=5)


if __name__ == "__main__":
    main()
