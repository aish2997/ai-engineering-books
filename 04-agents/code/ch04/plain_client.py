"""An MCP client written by hand, printing every message in both directions.

    python -m ch04.plain_client          # talks to the hand-written server
    python -m ch04.plain_client sdk      # talks to the SDK server; the messages are the same
"""

from __future__ import annotations

import json
import subprocess
import sys
from typing import Any

VERSION = "2026-07-28"
META = "io.modelcontextprotocol/"


class PlainClient:
    def __init__(self, command: list[str], show: bool = True) -> None:
        # The client starts the server as a child process and owns its stdin and stdout.
        self.proc = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
        self.next_id = 0
        self.show = show

    def request(self, method: str, **params: Any) -> dict[str, Any]:
        self.next_id += 1
        # There is no handshake: every request says which protocol version it speaks and who is asking.
        params["_meta"] = {META + "protocolVersion": VERSION, META + "clientInfo": {"name": "plain-client", "version": "0.1.0"},
                           META + "clientCapabilities": {}}
        message = {"jsonrpc": "2.0", "id": self.next_id, "method": method, "params": params}
        self._print("-->", message)
        assert self.proc.stdin and self.proc.stdout
        self.proc.stdin.write(json.dumps(message) + "\n")
        self.proc.stdin.flush()
        reply = json.loads(self.proc.stdout.readline())
        self._print("<--", reply)
        return reply

    def close(self) -> None:
        assert self.proc.stdin
        self.proc.stdin.close()  # closing stdin is the shutdown signal
        self.proc.wait(timeout=5)

    def _print(self, arrow: str, message: dict[str, Any]) -> None:
        if not self.show:
            return
        text = json.dumps(message)
        if arrow == "-->" and self.next_id > 1:  # the _meta block is identical on every request; print it once
            text = text.replace(json.dumps(message["params"]["_meta"]), '{"...": "as above"}')
        print(arrow, shorten(text))


def shorten(text: str, width: int = 420) -> str:
    return text if len(text) <= width else text[:width] + f" ...({len(text) - width} more characters)"


def main() -> None:
    module = "ch04.server" if sys.argv[1:] == ["sdk"] else "ch04.plain_server"
    client = PlainClient([sys.executable, "-m", module])
    client.request("server/discover")
    client.request("tools/list")
    client.request("tools/call", name="get_metric", arguments={"ticker": "NVK", "metric": "gross_margin", "period": "2026-Q3"})
    client.request("tools/call", name="get_metric", arguments={"ticker": "NVK", "metric": "gross_margin", "period": "2027-Q1"})
    client.request("tools/call", name="get_stock_price", arguments={"ticker": "NVK"})
    client.close()


if __name__ == "__main__":
    main()
