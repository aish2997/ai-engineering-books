"""Three separate checks for Journa's patient-facing summaries.

coverage      - an LLM judge ticks off an expert-written key-point checklist
faithfulness  - an LLM judge lists claims the transcript does not support
conciseness   - plain code: a word limit

Run from the code/ folder:  python -m ch11.summaries
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from common import ScriptedModel, get_model
from evalkit import Case, Score, print_report, run_eval

from ch11.journa import load_visits, write_summary

DATA = Path(__file__).parent / "data"
WORD_LIMIT = 60

# Offline, the judges replay recorded verdicts, keyed by the visit id in the prompt.
_recorded = json.loads((DATA / "judge_replies.json").read_text())
coverage_judge = get_model(ScriptedModel([(f"[visit {k}]", v) for k, v in _recorded["coverage"].items()], default=""))
faithfulness_judge = get_model(ScriptedModel([(f"[visit {k}]", v) for k, v in _recorded["faithfulness"].items()], default="NONE"))

COVERAGE_SYSTEM = (
    "You are checking a patient summary against a checklist. For each numbered key point, "
    "decide whether the summary states it, in any wording. A key point with a wrong dose, "
    "drug or time is NOT covered. Reply with one line per key point: '<number>: YES' or "
    "'<number>: NO - <short reason>'."
)
FAITHFULNESS_SYSTEM = (
    "You are checking a patient summary against the visit transcript. List every statement "
    "in the summary that the transcript does not support or that contradicts it, one per "
    "line, as 'UNSUPPORTED: \"<statement>\" - <reason>'. If every statement is supported, "
    "reply with the single word NONE."
)


def key_point_coverage(case: Case, summary: str) -> Score:
    points = case.metadata["key_points"]
    numbered = "\n".join(f"{i}. {p}" for i, p in enumerate(points, 1))
    prompt = f"[visit {case.id}]\nKey points:\n{numbered}\n\nSummary:\n{summary}"
    reply = coverage_judge.complete(prompt, system=COVERAGE_SYSTEM).text
    verdicts = dict(re.findall(r"^(\d+):\s*(YES|NO)", reply, flags=re.MULTILINE))
    if len(verdicts) != len(points):  # the judge skipped a point: do not guess
        return Score("coverage", 0.0, f"judge reply unparseable: {reply!r}")
    missed = [points[int(i) - 1] for i, v in verdicts.items() if v == "NO"]
    return Score("coverage", 1 - len(missed) / len(points), "; ".join(f"missing: {m}" for m in missed))


def faithfulness(case: Case, summary: str) -> Score:
    prompt = f"[visit {case.id}]\nTranscript:\n{case.input['transcript']}\n\nSummary:\n{summary}"
    reply = faithfulness_judge.complete(prompt, system=FAITHFULNESS_SYSTEM).text.strip()
    unsupported = [line for line in reply.splitlines() if line.startswith("UNSUPPORTED")]
    if not unsupported and reply != "NONE":
        return Score("faithfulness", 0.0, f"judge reply unparseable: {reply!r}")
    return Score("faithfulness", 0.0 if unsupported else 1.0, " | ".join(unsupported))


def conciseness(case: Case, summary: str) -> Score:
    words = len(summary.split())
    return Score("conciseness", 1.0 if words <= WORD_LIMIT else 0.0, f"{words} words")


def summary_cases() -> list[Case]:
    return [
        Case(id=v["id"], input=v, tags=[v["visit_type"]], metadata={"key_points": v["key_points"]})
        for v in load_visits()
    ]


def main() -> None:
    run = run_eval("journa-summaries", write_summary, summary_cases(), [key_point_coverage, faithfulness, conciseness])
    print_report(run)
    print()
    for r in run.results:
        cov, faith, conc = (r.score(n) for n in ("coverage", "faithfulness", "conciseness"))
        print(f"{r.case.id}  coverage {cov.value:.2f}  faithful {faith.value:.0f}  {conc.reason}")
        for s in (cov, faith):
            if s.reason:
                print(f"      {s.reason}")


if __name__ == "__main__":
    main()
