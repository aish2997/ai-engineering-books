"""Kvartal's MCP server, written with the official Python SDK.

    python -m ch04.server                  # stdio: a client starts this as a subprocess
    python -m ch04.server --http           # streamable HTTP on http://127.0.0.1:8931/mcp
    python -m ch04.server --http --auth    # the same, but every request needs a bearer token
"""

from __future__ import annotations

import sys
from typing import Annotated, Any, Literal

from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ResourceNotFoundError, ToolError
from mcp.types import ToolAnnotations
from pydantic import Field

from ch04 import kvartal_data as data

Ticker = Literal["NVK", "HLD", "BWE", "CST"]
Period = Annotated[str, Field(pattern=r"^20\d\d-Q[1-4]$", description="A fiscal quarter, for example 2026-Q3.")]
READ_ONLY = ToolAnnotations(read_only_hint=True, open_world_hint=False)

PORT = 8931
URL = f"http://127.0.0.1:{PORT}/mcp"


def build_server(auth: bool = False) -> MCPServer:
    extra: dict[str, Any] = {}
    if auth:
        from ch04.auth import auth_settings, verifier
        extra = {"token_verifier": verifier(), "auth": auth_settings(URL)}

    mcp = MCPServer(
        "Kvartal", version="1.0.0",
        instructions="Financial metrics and filing passages for the companies Kvartal covers. Cite filing ids when you quote a passage.",
        **extra,
    )

    # --- tools: actions the model decides to take -----------------------------

    @mcp.tool(annotations=READ_ONLY)
    def search_filings(
        query: Annotated[str, Field(description="Words to look for, for example 'gross margin decline'.")],
        ticker: Ticker | None = None,
        period: Period | None = None,
        limit: Annotated[int, Field(ge=1, le=5, description="Maximum passages to return.")] = 3,
    ) -> dict[str, Any]:
        """Search passages from earnings calls and 10-Q filings by keyword.

        Returns up to `limit` passages, best match first, each with a filing_id to cite.
        Filter by ticker and period whenever the question names them.
        """
        passages = data.search(query, ticker, period, limit)
        if not passages:
            return {"passages": [], "note": "no passage matched; try fewer or different words, or drop the period filter"}
        return {"passages": passages}

    @mcp.tool(annotations=READ_ONLY)
    def get_metric(ticker: Ticker, metric: Literal["revenue", "gross_margin", "operating_margin", "free_cash_flow"], period: Period) -> dict[str, Any]:
        """Get one reported financial metric for one company and one quarter.

        Margins are in percent; revenue and free cash flow are in USD million. To compare
        quarters, call this once per quarter: the calls can be made in parallel.
        """
        try:
            return data.metric(ticker, metric, period)
        except ValueError as exc:
            raise ToolError(str(exc)) from None  # the model reads this and can correct the call

    # --- resources: data the application attaches as context ------------------

    @mcp.resource("kvartal://companies", mime_type="application/json")
    def companies() -> dict[str, Any]:
        """The companies Kvartal covers and the quarters available."""
        return {"companies": data.COMPANIES, "periods": data.PERIODS}

    @mcp.resource("kvartal://filings/{filing_id}", mime_type="text/plain")
    def filing(filing_id: str) -> str:
        """The full text of one filing passage."""
        for f in data.FILINGS:
            if f["id"] == filing_id:
                return f"{f['ticker']} {f['period']} {f['source']} {f['speaker']}\n\n{f['text']}".replace("  ", " ")
        raise ResourceNotFoundError(f"no filing passage with id {filing_id!r}")

    # --- prompts: templates a user picks from a menu --------------------------

    @mcp.prompt(title="Quarter review")
    def quarter_review(ticker: str, period: str) -> str:
        """Draft a one-page review of a company's quarter with cited sources."""
        return (
            f"Write a one-page review of {ticker}'s {period} quarter for an investment analyst.\n"
            "1. Use get_metric for revenue, gross_margin, operating_margin and free_cash_flow, for this quarter and the one before.\n"
            "2. Use search_filings to find what management said about each number that moved.\n"
            "3. State each figure with its unit, and cite the filing_id after every claim taken from a passage.\n"
            "Do not give an opinion on the share price."
        )

    return mcp


mcp = build_server(auth="--auth" in sys.argv)

if __name__ == "__main__":
    if "--http" in sys.argv:
        mcp.run(transport="streamable-http", port=PORT)
    else:
        mcp.run()
