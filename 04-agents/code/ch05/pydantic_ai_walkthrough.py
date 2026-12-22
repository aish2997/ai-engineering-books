"""The Kvartal analyst as a Pydantic AI agent: typed tools, a typed output,
and an output validator that sends the model back to fix its report.

Needs `pydantic-ai-slim` (see requirements.txt). Runs offline: the model is
a Pydantic AI FunctionModel, a Python function standing in for a model.

Run from the code/ folder:  python -m ch05.pydantic_ai_walkthrough
"""

from __future__ import annotations

import os
from typing import Literal

os.environ.setdefault("PYDANTIC_AI_NO_BANNER", "1")  # the library prints a start-up banner otherwise

from pydantic import BaseModel
from pydantic_ai import Agent, ModelMessage, ModelResponse, ModelRetry, RunContext, ToolCallPart, capture_run_messages
from pydantic_ai.models.function import AgentInfo, FunctionModel

from .analyst import SYSTEM, TASK, trend_label
from .kvartal import FIGURES, KvartalWorld, gross_margin
from .scripted import THREE, WINDOW


class MarginReport(BaseModel):
    quarters: list[str]
    margins: dict[str, dict[str, float]]
    trend: dict[str, Literal["rising", "falling", "flat"]]
    summary: str


agent = Agent(output_type=MarginReport, deps_type=KvartalWorld, instructions=SYSTEM, retries={"output": 2})


@agent.tool
def get_financials(ctx: RunContext[KvartalWorld], ticker: str, quarter: str) -> dict:
    """Get revenue, cost of revenue and operating income for one company and quarter, in USD millions."""
    return ctx.deps.get_financials(ticker, quarter)


@agent.output_validator
def grounded(ctx: RunContext[KvartalWorld], report: MarginReport) -> MarginReport:
    """Reject a report with a figure that no lookup in this run backs, or that the lookups contradict."""
    problems = []
    for ticker, row in report.margins.items():
        for quarter, value in row.items():
            if (ticker, quarter) not in ctx.deps.lookups:
                problems.append(f"{ticker} {quarter}: no get_financials lookup backs the figure {value}")
            elif abs(value - gross_margin(*FIGURES[(ticker, quarter)][:2])) > 0.05:
                problems.append(f"{ticker} {quarter}: the report says {value}, the lookups give {gross_margin(*FIGURES[(ticker, quarter)][:2])}")
    if problems:
        raise ModelRetry("The report failed these checks: " + "; ".join(problems) + ". Fix them and submit again.")
    return report


def scripted_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    """Stands in for a model: skips one lookup, invents that figure, and repairs it when told."""
    tool_returns = [p for m in messages for p in m.parts if p.part_kind == "tool-return"]
    returns = [p for p in tool_returns if p.tool_name == "get_financials"]
    retried = any(p.outcome == "retried" for p in tool_returns)  # the validator's message comes back this way
    wanted = [(t, q) for t in THREE for q in WINDOW if retried or (t, q) != ("HLDN", "2026-Q1")]
    have = {(r.content["ticker"], r.content["quarter"]): r.content for r in returns}
    missing = [cell for cell in wanted if cell not in have]
    if missing:
        return ModelResponse(parts=[ToolCallPart("get_financials", {"ticker": t, "quarter": q}) for t, q in missing])
    margins = {t: {q: gross_margin(have[(t, q)]["revenue"], have[(t, q)]["cost_of_revenue"]) if (t, q) in have else 30.8
                   for q in WINDOW} for t in THREE}
    report = {"quarters": WINDOW, "margins": margins,
              "trend": {t: trend_label(row[WINDOW[0]], row[WINDOW[-1]]) for t, row in margins.items()},
              "summary": "Nordvik's margin is rising, Halden's is falling, Brightwell's is rising."}
    return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, report)])


def main() -> None:
    world = KvartalWorld()
    with capture_run_messages() as messages:
        result = agent.run_sync(TASK + " Their tickers are NDVK, HLDN and BRWL.", model=FunctionModel(scripted_model), deps=world)
    for message in messages:
        calls = [p for p in message.parts if p.part_kind == "tool-call"]
        if calls:
            shown = ", ".join(" ".join(c.args.values()) for c in calls) if len(calls) == 1 and calls[0].tool_name == "get_financials" else ""
            print(f"model -> {calls[0].tool_name} x{len(calls)} {shown}".rstrip())
        for part in message.parts:
            if part.part_kind == "tool-return" and part.outcome == "retried":
                print(f"retry -> {part.content}")
    print()
    for ticker, row in result.output.margins.items():
        print(f"{ticker}  {list(row.values())}  {result.output.trend[ticker]}")
    print(f"lookups made: {len(world.lookups)} | model requests: {result.usage.requests}")


if __name__ == "__main__":
    main()
