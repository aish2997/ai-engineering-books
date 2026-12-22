"""Exercise 3: an exact-path test fails runs that did the job.

Compare three ways of grading task t03 (a simple refund) over ten trials:
an exact match on the tool sequence, a looser trajectory rule, and the
end-state check.
"""

from ch10.environment import DATA
from ch10.evaluate import run_trial
from evalkit import load_cases

REFERENCE = ["lookup_order", "issue_refund"]


def required_in_order(tools: list[str], required: list[str]) -> bool:
    """True if `required` appears in `tools` in order; extra calls are allowed."""
    remaining = iter(tools)
    return all(name in remaining for name in required)


def main() -> None:
    cases = [c for c in load_cases(DATA / "tasks.jsonl") if c.id == "t03"]
    exact = loose = outcome = 0
    for trial in range(1, 11):
        result = run_trial(cases, trial).results[0]
        tools = result.output.tool_names()
        exact += tools == REFERENCE
        loose += required_in_order(tools, REFERENCE)
        outcome += result.score("task_completed").passed
        print(f"trial {trial:>2}: {tools}")
    print(f"\nexact path match   {exact}/10")
    print(f"required in order  {loose}/10")
    print(f"end-state check    {outcome}/10")


if __name__ == "__main__":
    main()
