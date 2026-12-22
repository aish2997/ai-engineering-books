"""The whole eval programme, in the order the chapter builds it.

    python -m ch16.run_all
"""

from . import gates, judge, report, retrieval_eval, scorers, suite, tool_check

STEPS = [
    ("Step 2: dataset", suite.main),
    ("Step 3: code scorers", scorers.main),
    ("Step 4: judge calibration", judge.main),
    ("Step 5: retrieval", retrieval_eval.main),
    ("Step 6: tool end state", tool_check.main),
    ("Step 7: gate on v3", lambda: gates.main("v3", "v2")),
    ("Step 7: gate on v4", lambda: gates.main("v4", "v3")),
    ("Step 9: release report", report.main),
]

if __name__ == "__main__":
    for title, step in STEPS:
        print(f"\n=== {title} ===")
        step()
