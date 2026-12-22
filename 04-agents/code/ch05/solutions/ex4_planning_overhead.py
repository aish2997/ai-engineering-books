"""Exercise 4: how many of the to-do agent's tokens are spent on the plan itself?

Run from the code/ folder:  python -m ch05.solutions.ex4_planning_overhead
"""

import json

from common import estimate_tokens

from ..kvartal import KvartalWorld
from ..run_todo import run_with_todos


def main() -> None:
    run, _ = run_with_todos(KvartalWorld())
    written = 0  # tokens the model wrote as to-do calls (output tokens)
    resent = 0  # tokens of to-do calls and results sent again as input on later turns
    turns_after = 0
    for m in reversed(run.messages):
        if m["role"] == "assistant":
            turns_after += 1
            for tc in m.get("tool_calls", []):
                if tc.name.startswith("todo_"):
                    size = estimate_tokens(tc.name + json.dumps(tc.args))
                    written += size
                    resent += size * (turns_after - 1)
        elif m["role"] == "tool" and m["name"].startswith("todo_"):
            resent += estimate_tokens(m["content"]) * turns_after
    print(f"output tokens spent writing to-do calls: {written} of {run.output_tokens} ({written / run.output_tokens:.0%})")
    print(f"input tokens spent re-reading to-do calls and results: {resent} of {run.input_tokens} ({resent / run.input_tokens:.0%})")


if __name__ == "__main__":
    main()
