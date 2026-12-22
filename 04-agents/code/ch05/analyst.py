"""Shared pieces for chapter 5: the task, the report format, the verifier,
a to-do list tool, and helpers for reading a run's messages."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any, Literal, Sequence

from agentkit import Tool, ToolError, tool
from common import Message, Model, Reply

from .kvartal import QUARTERS, KvartalWorld, gross_margin

TASK = "Compare gross margin trends for Nordvik Software, Halden Retail and Brightwell Devices over the last four quarters."

SYSTEM = """You are Kvartal's analyst agent. You answer questions about company financials using the tools.

- The latest calendar quarter is 2026-Q3.
- Gross margin is (revenue - cost of revenue) / revenue, as a percentage to one decimal place.
- A trend is "rising" if the last quarter's margin is more than 0.5 points above the first quarter's,
  "falling" if it is more than 0.5 points below, otherwise "flat".
- Every company in a comparison must cover the same quarters.
- Finish with one JSON object and nothing after it:
  {"quarters": [...], "margins": {"TICKER": {"2026-Q1": 12.3, ...}}, "trend": {"TICKER": "rising"}, "summary": "..."}"""


# --- reading a run's messages -------------------------------------------------


def _results(messages: Sequence[Message], name: str) -> list[dict[str, Any]]:
    """Parsed results of every successful call to the tool `name`."""
    return [json.loads(m["content"]) for m in messages if m["role"] == "tool" and m["name"] == name and not m.get("is_error")]


def lookups_in(messages: Sequence[Message]) -> dict[tuple[str, str], tuple[float, float]]:
    """(ticker, quarter) -> (revenue, cost of revenue), from the tool results in `messages`."""
    return {(r["ticker"], r["quarter"]): (r["revenue"], r["cost_of_revenue"]) for r in _results(messages, "get_financials")}


def calcs_in(messages: Sequence[Message]) -> dict[str, float]:
    """expression -> result, from the calculator results in `messages`."""
    return {r["expression"]: r["result"] for r in _results(messages, "calculate")}


def margin_expression(revenue: float, cost: float) -> str:
    return f"({revenue} - {cost}) / {revenue} * 100"


def trend_label(first: float, last: float) -> str:
    change = round(last - first, 1)
    return "rising" if change > 0.5 else "falling" if change < -0.5 else "flat"


# --- the report -----------------------------------------------------------------


def parse_report(text: str) -> dict[str, Any] | None:
    """The JSON object in the agent's final answer, or None."""
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        return None
    try:
        report = json.loads(match.group())
    except json.JSONDecodeError:
        return None
    return report if isinstance(report, dict) else None


def print_report(text: str) -> None:
    report = parse_report(text)
    if report is None:
        print("  (no report)")
        return
    quarters = report["quarters"]
    print("        " + "".join(f"{q:>9}" for q in quarters) + "   trend")
    for ticker, row in report["margins"].items():
        cells = "".join(f"{row.get(q, float('nan')):>9.1f}" for q in quarters)
        print(f"  {ticker:<6}{cells}   {report['trend'].get(ticker, '?')}")
    print(f"  {report.get('summary', '')}")


def verify(text: str, messages: Sequence[Message], companies: int = 3, quarters: int = 4) -> list[str]:
    """Check a report against the run that produced it. Returns the problems found.

    Nothing here knows the right answer. It checks the report's shape, that
    every figure is backed by a lookup made in this run, and that the
    arithmetic and the trend labels follow from those lookups.
    """
    report = parse_report(text)
    if report is None:
        return ["the answer does not contain a JSON report"]
    problems: list[str] = []
    qs, margins, trend = report.get("quarters", []), report.get("margins", {}), report.get("trend", {})
    if len(margins) != companies:
        problems.append(f"expected {companies} companies, found {len(margins)}")
    start = QUARTERS.index(qs[0]) if qs and qs[0] in QUARTERS else -1
    if len(qs) != quarters or start < 0 or qs != QUARTERS[start : start + quarters]:
        problems.append(f"quarters must be {quarters} consecutive quarters, found {qs}")
    looked_up = lookups_in(messages)
    for ticker, row in margins.items():
        clean = True
        for q in qs:
            if q not in row:
                problems.append(f"{ticker} {q}: missing from the report")
                clean = False
            elif (ticker, q) not in looked_up:
                problems.append(f"{ticker} {q}: no get_financials lookup in this run backs the figure {row[q]}")
                clean = False
            elif abs(row[q] - gross_margin(*looked_up[(ticker, q)])) > 0.05:
                problems.append(f"{ticker} {q}: the report says {row[q]}, the looked-up figures give {gross_margin(*looked_up[(ticker, q)])}")
                clean = False
        if clean and qs and trend.get(ticker) != trend_label(row[qs[0]], row[qs[-1]]):
            problems.append(f"{ticker}: trend is labelled {trend.get(ticker)!r}, the figures say {trend_label(row[qs[0]], row[qs[-1]])!r}")
    return problems


def grade(text: str, world: KvartalWorld) -> tuple[int, int]:
    """(cells right, cells expected) against the true figures. For the book's tables only."""
    report = parse_report(text) or {"quarters": [], "margins": {}}
    truth = world.true_margins(list(report["margins"]), report["quarters"])
    right = sum(1 for t, row in truth.items() for q, v in row.items() if report["margins"][t].get(q) == v)
    return right, 12


# --- a to-do list the agent keeps -----------------------------------------------

Status = Literal["pending", "in_progress", "done", "blocked"]
_MARK = {"pending": "[ ]", "in_progress": "[~]", "done": "[x]", "blocked": "[!]"}


class TodoList:
    """The agent's plan, held by your code and edited through two tools."""

    def __init__(self) -> None:
        self.items: list[dict[str, str]] = []
        self.rewrites = 0

    def render(self) -> str:
        lines = [f"{_MARK[i['status']]} {n}. {i['text']}" + (f"  ({i['note']})" if i["note"] else "") for n, i in enumerate(self.items, 1)]
        return "\n".join(lines) or "(empty)"

    def open_items(self) -> list[str]:
        return [i["text"] for i in self.items if i["status"] != "done"]

    def todo_write(self, items: list) -> str:
        if not items:
            raise ToolError("give at least one item")
        self.items = [{"text": str(t), "status": "pending", "note": ""} for t in items]
        self.rewrites += 1
        return self.render()

    def todo_update(self, item: int, status: Status, note: str = "") -> str:
        if not 1 <= item <= len(self.items):
            raise ToolError(f"no item {item}; the list has items 1 to {len(self.items)}")
        if status not in _MARK:
            raise ToolError(f"status must be one of: {', '.join(_MARK)}")
        self.items[item - 1].update(status=status, note=note)
        return self.render()

    def tools(self) -> list[Tool]:
        return [
            tool(self.todo_write, description="Write your plan as a list of short steps, replacing any earlier list. Do this before any other work, and again if the plan has to change."),
            tool(self.todo_update, description="Set one step's status (pending, in_progress, done or blocked), with an optional note. Returns the whole list."),
        ]


# --- measuring and printing -------------------------------------------------------


class Meter:
    """Wraps a model and counts its calls and tokens."""

    def __init__(self, model: Model) -> None:
        self.model, self.calls, self.input_tokens, self.output_tokens = model, 0, 0, 0

    def chat(self, messages: Sequence[Message], system: str = "", tools: Sequence[dict] | None = None, max_tokens: int = 16000) -> Reply:
        reply = self.model.chat(messages, system=system, tools=tools, max_tokens=max_tokens)
        self.calls += 1
        self.input_tokens += reply.input_tokens
        self.output_tokens += reply.output_tokens
        return reply

    def complete(self, prompt: str, system: str = "", max_tokens: int = 16000) -> Reply:
        return self.chat([{"role": "user", "content": prompt}], system=system, max_tokens=max_tokens)


@dataclass
class Usage:
    model_calls: int = 0
    tool_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0

    def add(self, other: Any) -> None:
        """Add a Run's or a Meter's counts."""
        self.model_calls += getattr(other, "model_calls", getattr(other, "calls", 0))
        self.tool_calls += len(getattr(other, "steps", []))
        self.input_tokens += other.input_tokens
        self.output_tokens += other.output_tokens


def print_turns(messages: Sequence[Message], start: int = 0) -> None:
    """Print one line per model turn: its thought, and its tool calls grouped by tool."""
    errors = {m["tool_call_id"]: m["content"] for m in messages if m["role"] == "tool" and m.get("is_error")}
    turn = 0
    for m in messages[start:]:
        if m["role"] != "assistant":
            continue
        turn += 1
        calls = m.get("tool_calls", [])
        if not calls:
            print(f"  turn {turn:>2}: final answer")
            continue
        groups: dict[str, list[str]] = {}
        for tc in calls:
            groups.setdefault(tc.name, []).append(" ".join(str(v) for v in tc.args.values() if not isinstance(v, list)))
        parts = []
        for name, args in groups.items():
            shown = "; ".join(args) if len(args) <= 4 and name != "calculate" else ""
            count = f" x{len(args)}" if len(args) > 1 else ""
            parts.append(f"{name}{count}" + (f" ({shown})" if shown else ""))
        thought = f"{m['content']}\n           " if m.get("content") else ""
        print(f"  turn {turn:>2}: {thought}{' + '.join(parts)}")
        for tc in calls:
            if tc.id in errors:
                print(f"           ! {errors[tc.id]}")
