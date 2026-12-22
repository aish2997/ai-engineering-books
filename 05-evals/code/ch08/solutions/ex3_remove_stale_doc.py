"""Exercise 3: fix the data problem and measure it.

    python -m ch08.solutions.ex3_remove_stale_doc

Removes the 2023 returns document from the knowledge base, then runs the
whole set with both fixes applied (full lookup result, no stale document).

The pass rate does not move. With the old document gone, "send back"
questions retrieve a different wrong document, because the current returns
policy never uses those words. The failure had two causes, and the nine
cases move from "outdated policy" to "wrong policy cited". Only a rerun
shows this.
"""

from __future__ import annotations

from pathlib import Path

from evalkit import compare, load_cases, run_eval

from ch08 import helpline
from ch08.scorers import correct

DATA = Path(__file__).parent.parent / "data"


def main() -> None:
    cases = load_cases(DATA / "cases.jsonl")
    truncation_fixed = run_eval("truncation fixed", lambda m: helpline.answer_message(m, None), cases, [correct])

    helpline.KNOWLEDGE_BASE[:] = [d for d in helpline.KNOWLEDGE_BASE if d["id"] != "returns-2023"]
    both = run_eval("stale document removed too", lambda m: helpline.answer_message(m, None), cases, [correct])

    for run in (truncation_fixed, both):
        print(f"{run.name:<28} {run.mean('correct'):.1%}")
    report = compare(truncation_fixed, both)["correct"]
    print(f"fixed {len(report['fixed'])}, regressed {len(report['regressed'])}")
    left = {}
    for r in both.failures("correct"):
        left[r.case.metadata["planted"]] = left.get(r.case.metadata["planted"], 0) + 1
    print("still failing:", left)
    example = next(r for r in both.failures("correct") if r.case.metadata["planted"] == "stale_doc")
    print(f"\n{example.case.input}\n  now retrieves: {helpline.step(example.output, 'retrieve')['output'][0]['title']}")


if __name__ == "__main__":
    main()
