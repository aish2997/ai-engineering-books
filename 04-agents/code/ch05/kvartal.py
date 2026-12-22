"""Kvartal's world for chapter 5: quarterly figures for five companies.

Kvartal answers questions over company filings. This file is a small,
fixed stand-in for its data: revenue, cost of revenue and operating income
per company and quarter, in millions of US dollars, with three tools an
agent can call. The companies and all figures are invented for the book.
"""

from __future__ import annotations

import ast
import operator
from typing import Any

from agentkit import Tool, ToolError, tool

QUARTERS = ["2025-Q2", "2025-Q3", "2025-Q4", "2026-Q1", "2026-Q2", "2026-Q3"]

COMPANIES: dict[str, dict[str, str]] = {
    "NDVK": {"name": "Nordvik Software", "sector": "software"},
    "NDVE": {"name": "Nordvik Energy", "sector": "energy"},
    "HLDN": {"name": "Halden Retail", "sector": "retail"},
    "BRWL": {"name": "Brightwell Devices", "sector": "hardware"},
    "CSTL": {"name": "Castellan Logistics", "sector": "logistics"},
}

# (ticker, quarter) -> (revenue, cost of revenue, operating income), USD millions
FIGURES: dict[tuple[str, str], tuple[float, float, float]] = {
    ("NDVK", "2025-Q2"): (398.2, 115.9, 83.6),
    ("NDVK", "2025-Q3"): (412.0, 117.8, 86.6),
    ("NDVK", "2025-Q4"): (431.5, 120.4, 90.6),
    ("NDVK", "2026-Q1"): (428.9, 116.7, 90.0),
    ("NDVK", "2026-Q2"): (447.3, 118.5, 94.0),
    ("NDVK", "2026-Q3"): (455.1, 117.4, 95.6),
    ("HLDN", "2025-Q2"): (1862.0, 1273.6, 130.3),
    ("HLDN", "2025-Q3"): (1904.5, 1304.6, 133.3),
    ("HLDN", "2025-Q4"): (2310.8, 1589.8, 161.8),
    ("HLDN", "2026-Q1"): (1795.3, 1290.8, 125.7),
    ("HLDN", "2026-Q2"): (1841.6, 1281.8, 128.9),
    ("HLDN", "2026-Q3"): (1923.4, 1348.3, 134.6),
    ("BRWL", "2025-Q2"): (655.4, 377.5, 72.1),
    ("BRWL", "2025-Q3"): (671.2, 389.3, 73.8),
    ("BRWL", "2025-Q4"): (718.6, 418.2, 79.1),
    ("BRWL", "2026-Q1"): (662.9, 391.8, 72.9),
    ("BRWL", "2026-Q2"): (689.0, 395.5, 75.8),
    ("BRWL", "2026-Q3"): (704.3, 400.7, 77.5),
    ("NDVE", "2025-Q2"): (2210.0, 1661.9, 265.2),
    ("NDVE", "2025-Q3"): (2154.7, 1639.7, 258.6),
    ("NDVE", "2025-Q4"): (2388.1, 1776.7, 286.6),
    ("NDVE", "2026-Q1"): (2460.3, 1818.2, 295.2),
    ("NDVE", "2026-Q2"): (2192.5, 1666.3, 263.1),
    ("NDVE", "2026-Q3"): (2105.9, 1617.3, 252.7),
    ("CSTL", "2025-Q2"): (540.3, 442.0, 32.4),
    ("CSTL", "2025-Q3"): (552.8, 450.0, 33.1),
    ("CSTL", "2025-Q4"): (601.4, 486.5, 36.1),
    ("CSTL", "2026-Q1"): (533.7, 440.8, 32.1),
    ("CSTL", "2026-Q2"): (560.2, 454.9, 33.6),
    ("CSTL", "2026-Q3"): (571.9, 461.5, 34.3),
}

_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv}


def _eval(node: ast.AST) -> float:
    """Evaluate a parsed arithmetic expression: numbers, + - * / and brackets only."""
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval(node.left), _eval(node.right))
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return -_eval(node.operand)
    raise ToolError("only numbers, + - * / and brackets are allowed")


def gross_margin(revenue: float, cost_of_revenue: float) -> float:
    """Gross margin in percent, to one decimal place."""
    return round((revenue - cost_of_revenue) / revenue * 100, 1)


class KvartalWorld:
    """The filings data plus the tools that read it.

    `unfiled` lists (ticker, quarter) pairs that have not been filed yet, for
    the re-planning example: `KvartalWorld(unfiled={("BRWL", "2026-Q3")})`.
    """

    def __init__(self, unfiled: set[tuple[str, str]] | None = None) -> None:
        self.unfiled = set(unfiled or set())
        self.lookups: list[tuple[str, str]] = []  # every successful get_financials call

    def find_company(self, name: str) -> list[dict[str, str]]:
        needle = name.strip().lower()
        found = [{"ticker": t, **c} for t, c in COMPANIES.items() if needle in c["name"].lower() or needle == t.lower()]
        if not found:
            raise ToolError(f"no company matches {name!r}; try a shorter part of the name")
        return found

    def get_financials(self, ticker: str, quarter: str) -> dict[str, Any]:
        ticker = ticker.strip().upper()
        if ticker not in COMPANIES:
            raise ToolError(f"unknown ticker {ticker!r}; use find_company to get the ticker")
        if quarter not in QUARTERS:
            raise ToolError(f"no data for {quarter!r}; quarters look like 2026-Q1 and run from {QUARTERS[0]} to {QUARTERS[-1]}")
        if (ticker, quarter) in self.unfiled:
            latest = [q for q in QUARTERS if (ticker, q) not in self.unfiled][-1]
            raise ToolError(f"{ticker} has not filed {quarter} yet; its latest filed quarter is {latest}")
        revenue, cost, op_income = FIGURES[(ticker, quarter)]
        self.lookups.append((ticker, quarter))
        return {"ticker": ticker, "quarter": quarter, "revenue": revenue, "cost_of_revenue": cost,
                "operating_income": op_income, "unit": "USD millions"}

    def calculate(self, expression: str) -> dict[str, Any]:
        try:
            value = _eval(ast.parse(expression, mode="eval").body)
        except SyntaxError:
            raise ToolError(f"could not parse {expression!r}; write plain arithmetic such as (431.5 - 120.4) / 431.5 * 100")
        except ZeroDivisionError:
            raise ToolError("division by zero")
        return {"expression": expression, "result": round(value, 4)}

    def tools(self) -> list[Tool]:
        return [
            tool(self.find_company, description="Find companies by name or part of a name. Returns ticker, full name and sector for every match."),
            tool(self.get_financials, description="Get one company's reported revenue, cost of revenue and operating income for one quarter, in USD millions. Takes a ticker such as NDVK and a calendar quarter such as 2026-Q1."),
            tool(self.calculate, description="Evaluate one arithmetic expression with + - * / and brackets, for example (431.5 - 120.4) / 431.5 * 100. Use this for every calculation; do not do arithmetic yourself."),
        ]

    def true_margins(self, tickers: list[str], quarters: list[str]) -> dict[str, dict[str, float]]:
        """The right answer, for grading in the book's examples. An agent never sees this."""
        return {t: {q: gross_margin(*FIGURES[(t, q)][:2]) for q in quarters} for t in tickers}
