"""The scripted models for chapter 5.

Each function below stands in for a model. It reads the conversation and
returns what a model would plausibly return at that point, including the
mistakes the chapter is about. Set AIBOOK_LIVE=1 to use a real model instead.
"""

from __future__ import annotations

import json
import re
from typing import Any, Sequence

from common import Message, Reply, ToolCall, call

from .analyst import calcs_in, lookups_in, margin_expression, trend_label
from .kvartal import COMPANIES, QUARTERS, gross_margin

NAMES = {c["name"]: t for t, c in COMPANIES.items()}
WINDOW = QUARTERS[-4:]  # 2025-Q4 .. 2026-Q3
THREE = ["NDVK", "HLDN", "BRWL"]


def _find(name: str) -> ToolCall:
    # `call("find_company", name=...)` would clash with call()'s own `name` parameter.
    return ToolCall(name="find_company", args={"name": name})


def _since_last_user(messages: Sequence[Message]) -> tuple[str, int]:
    """The latest user message, and how many model turns have followed it."""
    idx = max(i for i, m in enumerate(messages) if m["role"] == "user")
    return messages[idx]["content"], sum(1 for m in messages[idx:] if m["role"] == "assistant")


def build_report(cells: dict[str, dict[str, float]], quarters: list[str], summary: str = "") -> str:
    trend = {t: trend_label(row[quarters[0]], row[quarters[-1]]) for t, row in cells.items()}
    if not summary:
        summary = "; ".join(f"{t} {row[quarters[0]]}% to {row[quarters[-1]]}% ({trend[t]})" for t, row in cells.items()) + "."
    return json.dumps({"quarters": quarters, "margins": cells, "trend": trend, "summary": summary})


def careful_report(messages: Sequence[Message], quarters: list[str] = WINDOW) -> str:
    """A report in which every cell comes from a lookup and a calculator result."""
    looked_up, calcs = lookups_in(messages), calcs_in(messages)
    cells: dict[str, dict[str, float]] = {}
    for t in THREE:
        cells[t] = {}
        for q in quarters:
            rev, cost = looked_up[(t, q)]
            cells[t][q] = round(calcs.get(margin_expression(rev, cost), gross_margin(rev, cost)), 1)
    return build_report(cells, quarters)


# --- 1. the agent with no plan ------------------------------------------------------

# One call per turn, in the order the work occurred to it. Halden's 2026-Q1
# is never fetched: after the Q4 result the agent moves on to "the rest".
_NAIVE_STEPS: list[tuple[str, ToolCall]] = (
    [("I need the tickers first.", _find("Nordvik Software")),
     ("", _find("Halden Retail")),
     ("", _find("Brightwell Devices"))]
    + [("Now Nordvik's figures." if q == WINDOW[0] else "", call("get_financials", ticker="NDVK", quarter=q)) for q in WINDOW]
    + [("Now Halden.", call("get_financials", ticker="HLDN", quarter="2025-Q4")),
       ("Halden's remaining quarters.", call("get_financials", ticker="HLDN", quarter="2026-Q2")),
       ("", call("get_financials", ticker="HLDN", quarter="2026-Q3"))]
    + [("Now Brightwell." if q == WINDOW[0] else "", call("get_financials", ticker="BRWL", quarter=q)) for q in WINDOW]
)


def _naive_cells(messages: Sequence[Message], fix_arithmetic: bool) -> dict[str, dict[str, float]]:
    looked_up = lookups_in(messages)
    cells = {t: {q: gross_margin(*looked_up[(t, q)]) for q in WINDOW if (t, q) in looked_up} for t in THREE}
    cells["HLDN"].setdefault("2026-Q1", 30.8)  # never looked up: a plausible value between its neighbours
    cells["HLDN"] = {q: cells["HLDN"][q] for q in WINDOW}
    if not fix_arithmetic:
        cells["BRWL"]["2026-Q3"] = 41.1  # arithmetic done without the calculator; the right value is 43.1
    return cells


def naive_policy(messages: Sequence[Message], system: str, tools: Sequence[dict]) -> Any:
    """Interleaves thinking and acting with no plan, one call at a time."""
    latest, turns = _since_last_user(messages)
    if latest.startswith("Review your report"):
        return ("I rechecked each figure against the numbers I looked up. BRWL 2026-Q3 was wrong: "
                "(704.3 - 400.7) / 704.3 is 43.1%, not 41.1%, so Brightwell's trend is rising. The other figures stand.\n"
                + build_report(_naive_cells(messages, fix_arithmetic=True), WINDOW))
    if latest.startswith("Your report failed"):
        return _repair(messages, latest, turns)
    if turns < len(_NAIVE_STEPS):
        thought, tc = _NAIVE_STEPS[turns]
        return Reply(text=thought, tool_calls=[tc])
    return build_report(_naive_cells(messages, fix_arithmetic=False), WINDOW)


def _repair(messages: Sequence[Message], feedback: str, turns: int) -> Any:
    """Act on a verifier's list of problems: fetch what is missing, recalculate, resubmit."""
    missing = re.findall(r"(\w{4}) (\d{4}-Q\d): no get_financials lookup", feedback)
    wrong = re.findall(r"(\w{4}) (\d{4}-Q\d): the report says", feedback)
    if turns == 0 and missing:
        return [call("get_financials", ticker=t, quarter=q) for t, q in missing]
    if turns <= 1:
        looked_up = lookups_in(messages)
        return [call("calculate", expression=margin_expression(*looked_up[(t, q)])) for t, q in missing + wrong]
    return careful_report(messages)


# --- 2. the agent that keeps a to-do list ---------------------------------------------

TODO_ITEMS = [
    "Find the tickers for Nordvik Software, Halden Retail and Brightwell Devices",
    "Fetch revenue and cost of revenue for Nordvik Software, 2025-Q4 to 2026-Q3 (4 lookups)",
    "Fetch revenue and cost of revenue for Halden Retail, 2025-Q4 to 2026-Q3 (4 lookups)",
    "Fetch revenue and cost of revenue for Brightwell Devices, 2025-Q4 to 2026-Q3 (4 lookups)",
    "Calculate gross margin for all 12 company-quarters with the calculator",
    "Check that all 12 figures have a lookup and a calculation, then label each trend",
]


def _fetch(ticker: str, quarters: list[str] = WINDOW) -> list[ToolCall]:
    return [call("get_financials", ticker=ticker, quarter=q) for q in quarters]


def todo_policy(messages: Sequence[Message], system: str, tools: Sequence[dict]) -> Any:
    """Writes a plan first, works through it in batches, ticks items off."""
    latest, turns = _since_last_user(messages)
    if latest.startswith("Your report failed"):
        return _repair(messages, latest, turns)
    if turns == 0:
        return call("todo_write", items=TODO_ITEMS)
    if turns == 1:
        return [_find(n) for n in ("Nordvik Software", "Halden Retail", "Brightwell Devices")]
    if turns in (2, 3, 4):
        return [call("todo_update", item=turns - 1, status="done"), *_fetch(THREE[turns - 2])]
    if turns == 5:
        looked_up = lookups_in(messages)
        return [call("todo_update", item=4, status="done"),
                *[call("calculate", expression=margin_expression(*looked_up[(t, q)])) for t in THREE for q in WINDOW]]
    if turns == 6:
        return [call("todo_update", item=5, status="done"),
                call("todo_update", item=6, status="done", note="12 lookups, 12 calculations")]
    return careful_report(messages)


# --- 3. plan-and-execute: a planner, a step executor and a writer -----------------------

FIRST_PLAN = {
    "steps": [
        "Find the tickers for Nordvik Software, Halden Retail and Brightwell Devices.",
        "Fetch revenue and cost of revenue for Nordvik Software for 2025-Q4, 2026-Q1, 2026-Q2, 2026-Q3.",
        "Fetch revenue and cost of revenue for Halden Retail for 2025-Q4, 2026-Q1, 2026-Q2, 2026-Q3.",
        "Fetch revenue and cost of revenue for Brightwell Devices for 2025-Q4, 2026-Q1, 2026-Q2, 2026-Q3.",
        "Calculate gross margin for all three companies for 2025-Q4, 2026-Q1, 2026-Q2, 2026-Q3.",
    ],
    "note": "",
}

REVISED_PLAN = {
    "steps": [
        "Fetch revenue and cost of revenue for 2025-Q3 for Nordvik Software, Halden Retail and Brightwell Devices.",
        "Calculate gross margin for all three companies for 2025-Q3, 2025-Q4, 2026-Q1, 2026-Q2.",
    ],
    "note": "Brightwell Devices has not filed 2026-Q3, so all three companies are compared over 2025-Q3 to 2026-Q2.",
}


def planner_policy(messages: Sequence[Message], system: str, tools: Sequence[dict]) -> Any:
    prompt = messages[-1]["content"]
    return json.dumps(REVISED_PLAN if "FAILED" in prompt else FIRST_PLAN)


def _notes(task: str) -> dict[str, Any]:
    return json.loads(task.split("Known so far:\n", 1)[1])


def executor_policy(messages: Sequence[Message], system: str, tools: Sequence[dict]) -> Any:
    """Carries out one plan step. Sees the step and the notes, not the whole task."""
    task = messages[0]["content"]
    step = task.split("\n", 1)[0]
    errors = [m["content"] for m in messages if m["role"] == "tool" and m.get("is_error")]
    if errors:
        return "FAILED: " + errors[0].removeprefix("error: ")
    if any(m["role"] == "tool" for m in messages):
        return "Done."
    notes = _notes(task)
    names = [n for n in NAMES if n in step]
    quarters = re.findall(r"\d{4}-Q\d", step)
    if step.startswith("Step: Find"):
        return [_find(n) for n in names]
    if step.startswith("Step: Fetch"):
        return [call("get_financials", ticker=notes["tickers"][n], quarter=q) for n in names for q in quarters]
    figures = notes["figures"]
    return [call("calculate", expression=margin_expression(*figures[f"{t} {q}"])) for t in notes["tickers"].values() for q in quarters]


def writer_policy(messages: Sequence[Message], system: str, tools: Sequence[dict]) -> Any:
    """Writes the report from the notes. Uses only quarters every company has a calculation for."""
    prompt = messages[-1]["content"]
    notes = _notes(prompt)
    calcs, figures = notes["calculations"], notes["figures"]
    cells: dict[str, dict[str, float]] = {}
    for t in notes["tickers"].values():
        cells[t] = {q: round(calcs[e], 1) for q in QUARTERS
                    if f"{t} {q}" in figures and (e := margin_expression(*figures[f"{t} {q}"])) in calcs}
    shared = [q for q in QUARTERS if all(q in row for row in cells.values())][-4:]
    note = prompt.split("Planner's note: ", 1)[1].split("\n", 1)[0]
    cells = {t: {q: row[q] for q in shared} for t, row in cells.items()}
    summary = "; ".join(f"{t} {row[shared[0]]}% to {row[shared[-1]]}%" for t, row in cells.items()) + ". " + note
    return build_report(cells, shared, summary.strip())
