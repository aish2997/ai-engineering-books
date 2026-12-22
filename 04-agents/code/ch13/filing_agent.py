"""The agent that reads one filing: its tools, its completion check and its scripted model.

There is no user to ask, so "done" is decided by code: `submit_draft`
accepts a draft only when all five figures are recorded, each backed by a
quote that is really in the filing, and the numbers are consistent.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Sequence

from agentkit import Tool, ToolError, tool
from common import Message, ScriptedModel, ToolCall, get_model
from common.llm import Model, Response, ToolSpec

from .jobs import DATA

REQUIRED = ["revenue", "gross_profit", "operating_income", "net_income", "diluted_eps"]

SYSTEM_PROMPT = """You prepare a draft summary of one earnings filing for Kvartal's finance operations team.
Nobody is available to answer questions while you work.

Do this:
1. Read the filing's header and income statement.
2. Record five figures with record_figure: revenue, gross_profit, operating_income, net_income, diluted_eps.
   Money values are in millions of US dollars; check the units stated in the header. Give the exact line
   from the filing as the quote.
3. Call submit_draft with a summary of at most 120 words that states all five figures.

If a required figure is not stated in the filing, do not estimate it: call report_problem and stop."""


def _squash(text: str) -> str:
    return " ".join(text.split())


@dataclass
class FilingJob:
    """One filing and everything the agent has produced for it so far."""

    event: dict[str, Any]
    figures: dict[str, dict[str, Any]] = field(default_factory=dict)
    draft: str = ""
    problem: str = ""

    def __post_init__(self) -> None:
        self.text = (DATA / "filings" / self.event["file"]).read_text()
        parts = re.split(r"^## (\w+)\n", self.text, flags=re.M)
        self.sections = dict(zip(parts[1::2], (p.strip() for p in parts[2::2])))
        self.prior_revenue = json.loads((DATA / "prior_revenue.json").read_text()).get(self.event["filing_id"])

    # --- tools: bound to this one filing, so the agent cannot read or write anything else ---

    def list_sections(self) -> list[str]:
        return list(self.sections)

    def read_section(self, name: str) -> str:
        if name not in self.sections:
            raise ToolError(f"no section {name!r}; sections are: {', '.join(self.sections)}")
        return self.sections[name]

    def record_figure(self, name: str, value: float, quote: str) -> str:
        if name not in REQUIRED:
            raise ToolError(f"unknown figure {name!r}; record exactly these: {', '.join(REQUIRED)}")
        if _squash(quote) not in _squash(self.text):
            raise ToolError("the quote is not in the filing; copy the line exactly")
        note = ""
        if name == "revenue" and self.prior_revenue:
            ratio = value / self.prior_revenue
            if not 0.2 <= ratio <= 5:
                raise ToolError(
                    f"revenue {value:,.1f} is {ratio:,.0f}x the prior-year quarter ({self.prior_revenue:,.1f}, in $ millions). "
                    "Check the units stated in the header; all money values must be in millions of US dollars.")
            note = f" Prior-year quarter {self.prior_revenue:,.1f}; change {ratio - 1:+.1%}."
        if name == "gross_profit" and "revenue" in self.figures:
            note = f" Gross margin {value / self.figures['revenue']['value']:.1%}."
        self.figures[name] = {"value": value, "quote": _squash(quote)}
        return f"recorded {name} = {value:,.2f}.{note}"

    def submit_draft(self, summary: str) -> str:
        problems = [f"{n} is not recorded" for n in REQUIRED if n not in self.figures]
        f = {n: v["value"] for n, v in self.figures.items()}
        if not problems:
            if not abs(f["gross_profit"]) <= f["revenue"] or not abs(f["net_income"]) <= f["revenue"]:
                problems.append("gross profit and net income cannot exceed revenue; check units")
            problems += [f"the summary does not state {n} ({fmt(v)})" for n, v in f.items() if fmt(v) not in summary]
            if len(summary.split()) > 120:
                problems.append(f"the summary is {len(summary.split())} words; the limit is 120")
        if problems:
            raise ToolError("draft not accepted: " + "; ".join(problems))
        self.draft = summary
        return "draft accepted and sent for review"

    def report_problem(self, reason: str) -> str:
        self.problem = reason
        return "problem recorded; a person will handle this filing"

    def tools(self) -> list[Tool]:
        return [
            tool(self.list_sections, description="List the section names of the filing."),
            tool(self.read_section, description="Read one section of the filing by name."),
            tool(self.record_figure, description="Record one figure. name is one of: revenue, gross_profit, operating_income, "
                 "net_income, diluted_eps. Money values in millions of US dollars. quote is the exact line from the filing."),
            tool(self.submit_draft, description="Submit the summary for an analyst to review. Fails if a figure is missing or inconsistent."),
            tool(self.report_problem, description="Stop and report that the filing cannot be summarised, with the reason."),
        ]


def fmt(value: float) -> str:
    """How a figure is written in a summary: 412.6, -18.6, 0.48."""
    return f"{value:,.2f}" if abs(value) < 10 and round(value, 2) != round(value, 1) else f"{value:,.1f}"


# --- the scripted model -----------------------------------------------------

LABELS = {
    "revenue": r"(?:Revenue|Net sales)",
    "gross_profit": r"Gross profit",
    "operating_income": r"Operating income(?: \(loss\))?",
    "net_income": r"Net income(?: \(loss\))?",
    "diluted_eps": r"Diluted earnings(?: \(loss\))? per share",
}


def _find(statement: str, name: str) -> tuple[float, str] | None:
    """Stands in for the model reading a table: the line for a figure and its first number."""
    m = re.search(rf"^({LABELS[name]}\s+(\(?[\d,.]+\)?).*)$", statement, flags=re.M)
    if not m:
        return None
    raw = m.group(2)
    value = float(raw.strip("()").replace(",", ""))
    return (-value if raw.startswith("(") else value), m.group(1)


def call(tool_name: str, **args: Any) -> ToolCall:
    return ToolCall(tool_name, args)  # the shared `call` helper cannot pass an argument called "name"


def analyst_policy(messages: Sequence[Message], system: str, tools: Sequence[ToolSpec]) -> Response:
    results = [m for m in messages if m["role"] == "tool"]
    read = [tc.args["name"] for m in messages for tc in m.get("tool_calls", []) if tc.name == "read_section"]
    by_section = dict(zip(read, (m["content"] for m in results if m["name"] == "read_section")))
    if not results:
        return call("list_sections")
    sections: list[str] = json.loads(results[0]["content"])
    for name in ("header", "income_statement"):
        if name not in read:
            return call("read_section", name=name)
    statement = by_section["income_statement"]

    if not _find(statement, "revenue"):
        # Flaw: no consolidated table, so it pages through the segment tables again and again.
        segments = [s for s in sections if s.startswith("segment_")]
        return call("read_section", name=segments[(len(read) - 2) % len(segments)])
    missing = [n for n in REQUIRED if not _find(statement, n)]
    if missing:
        if any(m["name"] == "report_problem" for m in results):
            return "I could not complete this filing and have reported why."
        return call("report_problem", reason=f"{missing[0].replace('_', ' ')} is not stated in the filing "
                    "(it gives adjusted EBITDA only); I have not estimated it")

    # Flaw: the first attempt copies the number as printed and ignores "in thousands" in the header.
    recorded = [m for m in results if m["name"] == "record_figure"]
    scale = 1000 if any("Check the units" in m["content"] for m in recorded) else 1

    def record(name: str) -> Any:
        value, quote = _find(statement, name)  # type: ignore[misc]
        return call("record_figure", name=name, value=value if name == "diluted_eps" else round(value / scale, 1), quote=quote)

    ok = [m for m in recorded if not m.get("is_error")]
    if not ok:
        return record("revenue")
    if len(ok) == 1:
        return [record(n) for n in REQUIRED[1:]]
    if "highlights" not in read:
        return call("read_section", name="highlights")
    if any(m["name"] == "submit_draft" and not m.get("is_error") for m in results):
        return "Draft submitted for review."
    v = {n: (round(_find(statement, n)[0] / scale, 1) if n != "diluted_eps" else _find(statement, n)[0]) for n in REQUIRED}
    change = re.search(r"change ([+-][\d.]+%)", ok[0]["content"]).group(1)  # type: ignore[union-attr]
    margin = re.search(r"Gross margin ([\d.]+%)", ok[1]["content"]).group(1)  # type: ignore[union-attr]
    company = by_section["header"].splitlines()[0]
    first_highlight = by_section["highlights"].splitlines()[0]
    return call("submit_draft", summary=(
        f"{company}, Q3 2026. Revenue was ${fmt(v['revenue'])}M ({change} year on year). Gross profit was "
        f"${fmt(v['gross_profit'])}M, a gross margin of {margin}. Operating income was ${fmt(v['operating_income'])}M and "
        f"net income ${fmt(v['net_income'])}M; diluted EPS was ${fmt(v['diluted_eps'])}. {first_highlight}"))


def analyst_model() -> Model:
    return get_model(ScriptedModel(analyst_policy, name="scripted-analyst"))
