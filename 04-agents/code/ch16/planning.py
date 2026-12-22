"""A to-do list the agent keeps, and the completion check the loop runs on it.

The plan lives outside the message list (chapter 6's working state), so it
survives context trimming and is saved in every checkpoint.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from agentkit import Tool, ToolError, tool


@dataclass
class Plan:
    steps: list[str] = field(default_factory=list)
    done: list[int] = field(default_factory=list)  # 1-based step numbers

    def open_steps(self) -> list[str]:
        return [s for i, s in enumerate(self.steps, 1) if i not in self.done]

    def render(self) -> str:
        if not self.steps:
            return "(no plan)"
        return "\n".join(f"[{'x' if i in self.done else ' '}] {i}. {s}" for i, s in enumerate(self.steps, 1))


def plan_tool(plan: Plan) -> Tool:
    @tool
    def update_plan(steps: list[str], done: list[int]) -> str:
        """Write or update your to-do list for this request. Use it when the request needs more than one action.
        Send the full list of steps every time, in order, and in `done` the numbers (starting at 1) of the steps
        that are finished. Drop a step by leaving it out. Returns the list as it now stands."""
        if not steps or len(steps) > 8:
            raise ToolError("a plan has between 1 and 8 steps")
        bad = [n for n in done if not isinstance(n, int) or not 1 <= n <= len(steps)]
        if bad:
            raise ToolError(f"done must hold step numbers from 1 to {len(steps)}; got {bad}")
        plan.steps, plan.done = [str(s) for s in steps], sorted(set(done))
        return plan.render()

    return update_plan
