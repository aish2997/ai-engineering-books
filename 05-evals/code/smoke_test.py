"""Run with `python smoke_test.py` from the code/ folder to check the setup."""
import tempfile
from pathlib import Path

from common import ScriptedModel, get_model
from evalkit import Case, RunResult, Score, compare, print_report, run_eval

model = get_model(ScriptedModel([("refund", "Refunds take 5 business days."), ("opening", "We open at 9.")]))


def task(question: str) -> str:
    return model.complete(question, system="You are a support assistant.").text


def contains_expected(case: Case, output: str) -> Score:
    ok = case.expected.lower() in output.lower()
    return Score("contains_expected", 1.0 if ok else 0.0, "" if ok else f"missing {case.expected!r}")


cases = [
    Case("c1", "How long does a refund take?", "5 business days", tags=["refunds"]),
    Case("c2", "What are your opening hours?", "9", tags=["hours"]),
    Case("c3", "Do you ship to Norway?", "yes", tags=["shipping"]),
]
run = run_eval("smoke", task, cases, [contains_expected])
print_report(run, by_tag=True)
with tempfile.TemporaryDirectory() as d:
    run.save(Path(d) / "run.json")
    again = RunResult.load(Path(d) / "run.json")
print(compare(again, run))
