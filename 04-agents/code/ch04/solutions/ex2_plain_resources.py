"""Exercise 2: teach the hand-written server `resources/list` and `resources/read`.

    python -m ch04.solutions.ex2_plain_resources

The new handler wraps the chapter's `handle`. The script drives it directly with
request dictionaries, so you can see the results without starting a process.
"""

from __future__ import annotations

import json
from typing import Any

from ch04 import kvartal_data as data
from ch04.plain_server import META, VERSION, RpcError
from ch04.plain_server import handle as base_handle

ENVELOPE = {META + "protocolVersion": VERSION, META + "clientCapabilities": {}}


def handle(method: str, params: dict[str, Any]) -> dict[str, Any]:
    if method == "server/discover":
        result = base_handle(method, params)
        result["capabilities"]["resources"] = {}  # advertise the new capability
        return result
    if method == "resources/list":
        base_handle("tools/list", params)  # reuse the envelope checks
        resources = [{"uri": f"kvartal://filings/{f['id']}", "name": f["id"], "mimeType": "text/plain",
                      "description": f"{f['ticker']} {f['period']} {f['source']}"} for f in data.FILINGS]
        return {"resources": resources, "ttlMs": 60000, "cacheScope": "public"}
    if method == "resources/read":
        base_handle("tools/list", params)
        uri = params.get("uri", "")
        for f in data.FILINGS:
            if uri == f"kvartal://filings/{f['id']}":
                return {"contents": [{"uri": uri, "mimeType": "text/plain", "text": f["text"]}], "ttlMs": 60000, "cacheScope": "public"}
        raise RpcError(-32602, f"Resource not found: {uri}", {"uri": uri})  # not found is invalid params in this revision
    return base_handle(method, params)


def rpc(method: str, **params: Any) -> str:
    try:
        return json.dumps(handle(method, {**params, "_meta": ENVELOPE}))
    except RpcError as exc:
        return json.dumps({"error": {"code": exc.code, "message": exc.message}})


if __name__ == "__main__":
    print(rpc("server/discover")[:120], "...")
    print(rpc("resources/list")[:200], "...")
    print(rpc("resources/read", uri="kvartal://filings/BWE-2026Q3-call-02")[:200], "...")
    print(rpc("resources/read", uri="kvartal://filings/nope"))
