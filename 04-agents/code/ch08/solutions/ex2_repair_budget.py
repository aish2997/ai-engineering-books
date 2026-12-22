"""Exercise 2: stop a repair loop that is not converging.

Run from the code/ folder:  python -m ch08.solutions.ex2_repair_budget
"""

from __future__ import annotations

from dataclasses import replace
from typing import Sequence

from agentkit import Tool, ToolError, run_agent
from common import Message, ScriptedModel, ToolCall, ToolSpec, call

from ..buildr import SLUG_V1, SYSTEM_PROMPT, TEST_TEXT, BuildrWorld
from ..sandbox import LocalSandbox


def with_repair_budget(run_tests: Tool, max_failures: int = 3) -> Tool:
    """Wrap run_tests so that `max_failures` failing runs in a row end the attempt."""
    failures = {"in_a_row": 0}

    def fn() -> str:
        if failures["in_a_row"] >= max_failures:
            raise ToolError(f"repair budget used up: {max_failures} failing runs in a row. Stop editing and report what you tried and the last error.")
        result = str(run_tests.fn())
        failures["in_a_row"] = 0 if result.startswith("exit code 0") else failures["in_a_row"] + 1
        return result

    return replace(run_tests, fn=fn)


def stuck_model() -> ScriptedModel:
    """An agent that keeps making the same useless edit and rerunning the tests."""
    opening = [call("edit_file", path="blog/text.py", old="", new=SLUG_V1), call("edit_file", path="tests/test_text.py", old="", new=TEST_TEXT)]
    state = {"n": 0}

    def policy(messages: Sequence[Message], system: str, tools: Sequence[ToolSpec]) -> ToolCall | str:
        state["n"] += 1
        if state["n"] <= len(opening):
            return opening[state["n"] - 1]
        if "repair budget used up" in str(messages[-1]["content"]):
            return "I could not get slugify to pass after three attempts. The failing case is punctuation: 'C++ & Rust!' gives 'c++-&-rust!'. Handing back for review."
        if messages[-1]["name"] == "run_tests":
            state["flip"] = not state.get("flip", False)  # reword the docstring back and forth: an edit that fixes nothing
            a, b = '"A URL slug', '"A  URL slug'
            return call("edit_file", path="blog/text.py", old=a if state["flip"] else b, new=b if state["flip"] else a)
        return call("run_tests")

    return ScriptedModel(policy, name="scripted-stuck")


def main() -> None:
    with LocalSandbox() as box:
        world = BuildrWorld(box)
        tools = [with_repair_budget(t) if t.name == "run_tests" else t for t in world.tools()]
        run = run_agent(stuck_model(), tools, "Add slugify to blog/text.py with tests.", system=SYSTEM_PROMPT, max_steps=30)
        for step in run.steps:
            print(f"{step.index:>2}{'!' if step.is_error else ' '} {step.call.name:<10} {step.result.splitlines()[-1][:90]}")
        print(f"final: {run.final}\ntool calls: {len(run.steps)} (the step limit was 30)")


if __name__ == "__main__":
    main()
