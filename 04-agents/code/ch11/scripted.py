"""The scripted models for chapter 11: a single analyst, an orchestrator and a filing reader.

Offline, a "model" here is a function of the conversation. Each one reads
figures out of the tool results with regular expressions, which stands in
for a real model reading the text. What matters for the chapter is real in
both cases: which text each agent is sent, and how many tokens that is.
"""

from __future__ import annotations

import re
from typing import Sequence

from common import Message, ScriptedModel, call, get_model
from common.llm import Model, Response, ToolSpec

from .kvartal import COMPANIES

_FILING = re.compile(
    r"^(?P<company>.+?) AB \(publ\).*?\(Q(?P<q>\d)\).*?Net sales.*?were SEK (?P<revenue>[\d,]+) m\. "
    r"Gross margin was (?P<gross>[\d.]+)%\. Operating margin was (?P<operating>[\d.]+)%\..*?"
    r"On gross margin, (?P<reason>.+?)\. We continue",
    re.S,
)


def read(text: str) -> dict | None:
    """What a model takes from one filing."""
    m = _FILING.search(text)
    if not m:
        return None
    return {"company": m["company"], "q": int(m["q"]), "revenue": m["revenue"], "gross": float(m["gross"]),
            "operating": float(m["operating"]), "reason": m["reason"]}


def _results(messages: Sequence[Message], name: str) -> list[str]:
    return [m["content"] for m in messages if m["role"] == "tool" and m["name"] == name and not m.get("is_error")]


def write_report(trend: dict[str, tuple[float, float, str]]) -> str:
    """The final report, from {company: (Q1 gross margin, Q3 gross margin, reason)}."""
    ranked = sorted(trend.items(), key=lambda kv: kv[1][1] - kv[1][0], reverse=True)
    lines = ["Gross margin, Q1 to Q3 2026, most improved first:"]
    for i, (company, (q1, q3, reason)) in enumerate(ranked, 1):
        lines.append(f"{i}. {company}: {q1}% -> {q3}% ({q3 - q1:+.1f} points). Management: {reason}.")
    return "\n".join(lines)


# --- one agent that does everything ------------------------------------------

def single_policy(messages: Sequence[Message], system: str, tools: Sequence[ToolSpec]) -> Response:
    listed, texts = _results(messages, "list_filings"), _results(messages, "read_filing")
    if not listed:
        return [call("list_filings", company=name) for name in COMPANIES]
    if not texts:
        return [call("read_filing", filing_id=fid) for fid in re.findall(r'"id": "([A-Z]+-2026-Q\d)"', "".join(listed))]
    facts = [f for f in map(read, texts) if f]
    trend = {}
    for name in COMPANIES:
        by_q = {f["q"]: f for f in facts if f["company"] == name}
        trend[name] = (by_q[1]["gross"], by_q[3]["gross"], by_q[3]["reason"])
    return write_report(trend)


# --- the filing reader (sub-agent) -------------------------------------------

def reader_policy(messages: Sequence[Message], system: str, tools: Sequence[ToolSpec]) -> Response:
    brief = messages[0]["content"]
    company = next(name for name in COMPANIES if name in brief)
    ticker = COMPANIES[company]["ticker"]
    # A brief that names the metric and the periods gets exactly that. Anything
    # less and the reader has to guess what "research" means.
    focused = "gross margin" in brief.lower() and "q1" in brief.lower()
    listed, texts = _results(messages, "list_filings"), _results(messages, "read_filing")
    if not listed:
        return call("list_filings", company=company)
    if not texts:
        quarters = (1, 2, 3) if focused else (3,)  # the guess: the latest report is what matters
        return [call("read_filing", filing_id=f"{ticker}-2026-Q{q}") for q in quarters]
    facts = sorted((f for f in map(read, texts) if f), key=lambda f: f["q"])
    if focused:
        first, last = facts[0], facts[-1]
        series = ", ".join(f"Q{f['q']} {f['gross']}%" for f in facts)
        sources = ", ".join(f"{ticker}-2026-Q{f['q']}" for f in facts)
        return (
            f"{company} gross margin 2026: {series} (Q1 to Q3: {last['gross'] - first['gross']:+.1f} points).\n"
            f"Reason given in the Q3 report: {last['reason']}.\n"
            f"Sources: {sources}. Not found: nothing."
        )
    latest = facts[-1]
    return (
        f"{company} is active in {COMPANIES[company]['sector']}. In its latest interim report (Q3 2026) net sales were "
        f"SEK {latest['revenue']} m and the operating margin was {latest['operating']}%. The board does not publish a numerical "
        "forecast and expects market conditions to remain broadly similar. Overall the company appears to be performing in line with its plan."
    )


# --- the orchestrator --------------------------------------------------------

GOOD_BRIEF = (
    "Find the gross margin of {company} for each of Q1, Q2 and Q3 2026 from its interim reports, and the reason "
    "management gives for the change. This feeds a four-company comparison of margin trends, so I need the three "
    "percentages exactly as reported, not a general overview. Reply in at most four lines: the three figures, the "
    "Q1 to Q3 change in points, management's reason in one sentence, and the filing ids you used. If a figure is "
    "missing, say which one; do not estimate."
)
VAGUE_BRIEF = "Research {company}."


def orchestrator_policy(messages: Sequence[Message], system: str, tools: Sequence[ToolSpec]) -> Response:
    summaries = _results(messages, "research_company")
    if not summaries:
        # Whether the briefs are any good depends on what the orchestrator's own prompt says about briefing.
        template = GOOD_BRIEF if "every brief must" in system.lower() else VAGUE_BRIEF
        return [call("research_company", company=name, brief=template.format(company=name)) for name in COMPANIES]
    trend, latest = {}, {}
    for name, summary in zip(COMPANIES, summaries):
        figures = re.search(r"Q1 ([\d.]+)%.*Q3 ([\d.]+)%", summary)
        reason = re.search(r"Reason given in the Q3 report: (.+?)\.\n", summary)
        if figures and reason:
            trend[name] = (float(figures[1]), float(figures[2]), reason[1])
        else:
            latest[name] = float(re.search(r"operating margin was ([\d.]+)%", summary)[1])
    if len(trend) == len(COMPANIES):
        return write_report(trend)
    # No trend data came back. This orchestrator does what a model under pressure to answer often
    # does: it writes a ranking from the numbers it has, which answer a different question.
    ranked = sorted(latest.items(), key=lambda kv: kv[1], reverse=True)
    lines = ["Margin comparison, 2026, strongest first:"]
    lines += [f"{i}. {name}: operating margin {value}% in Q3; performing in line with plan." for i, (name, value) in enumerate(ranked, 1)]
    return "\n".join(lines)


def model_for(policy) -> Model:
    return get_model(ScriptedModel(policy))
