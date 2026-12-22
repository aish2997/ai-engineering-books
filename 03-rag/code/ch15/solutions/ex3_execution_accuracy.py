"""Exercise 3: execution accuracy for the SQL route, and the headcount bug.

Run from code/:  python -m ch15.solutions.ex3_execution_accuracy

Execution accuracy: run the generated query and compare the result with a
known answer. The expected values below are computed from facts.json in plain
Python, not with SQL, so the check does not share the query's mistakes.
"""

from __future__ import annotations

import json
from typing import Sequence

from common import Message, ScriptedModel, ToolSpec
from ragkit import CORPUS

from ..sqlroute import ask_sql, build_db, sql_model

FIXED = ("SELECT a.company, b.employees - a.employees AS added FROM quarterly a JOIN quarterly b "
         "ON a.ticker = b.ticker WHERE a.quarter = 'Q1' AND b.quarter = 'Q4' ORDER BY added DESC LIMIT 1")


def expected() -> dict[str, str]:
    facts = json.loads((CORPUS / "facts.json").read_text())
    rows: dict[str, list[dict]] = {}
    for f in facts:
        rows.setdefault(f["company"], []).append(f)
    mean = lambda values: sum(values) / len(values)
    segments: dict[str, float] = {}
    for f in rows["Brenna Retail"]:
        for name, sales in f["segments"].items():
            segments[name] = segments.get(name, 0) + sales
    return {
        "Which company had the highest average operating margin in 2025?":
            max(rows, key=lambda c: mean([f["operating_margin"] for f in rows[c]])),
        "What were Nordholm's total net sales for 2025?": str(sum(f["sales"] for f in rows["Nordholm Industrier"])),
        "What was the average gross margin of Kaldera across 2025?":
            f"{mean([f['gross_margin'] for f in rows['Kaldera Pharma']]):.3f}"[:-1],  # two decimals, not rounded
        "In which quarter did Solvik's capex peak?": max(rows["Solvik Energi"], key=lambda f: f["capex"])["quarter"],
        "Which company added the most employees over 2025?":
            max(rows, key=lambda c: rows[c][-1]["employees"] - rows[c][0]["employees"]),
        "What is the largest segment of Brenna by total sales for the year?": max(segments, key=segments.get),
    }


def fixed_model() -> ScriptedModel:
    inner = sql_model()

    def policy(messages: Sequence[Message], system: str, tools: Sequence[ToolSpec]) -> str:
        if "most employees" in str(messages[0]["content"]).lower():
            return FIXED
        return inner.chat(messages, system=system).text

    return ScriptedModel(policy, name="text-to-sql-fixed")


def accuracy(model: ScriptedModel) -> None:
    db, hits = build_db(), 0
    for question, want in expected().items():
        result = ask_sql(model, db, question)
        ok = result.status == "ok" and want in result.text
        hits += ok
        if not ok:
            print(f"  wrong: {question}\n    expected {want}; got {result.text}")
    print(f"  execution accuracy {hits}/{len(expected())}")


def main() -> None:
    print("scripted model:")
    accuracy(sql_model())
    print("with Q4 minus Q1 instead of MAX minus MIN:")
    accuracy(fixed_model())


if __name__ == "__main__":
    main()
