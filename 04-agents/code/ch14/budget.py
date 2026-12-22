"""Budgets: hard limits per task, enforced by the loop and not by the prompt.

Run from the code/ folder:  python -m ch14.budget
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from agentkit import Run, Step, Tool, execute
from common import Message, ScriptedModel, assistant, call, get_model, tool_result, user
from worlds.helpline import SYSTEM_PROMPT, HelplineWorld

from .meter import LARGE, MeteredModel, Trace, metered_tools


@dataclass(frozen=True)
class Budget:
    max_cost: float = float("inf")  # dollars
    max_seconds: float = float("inf")
    max_steps: int = 12

    def exceeded(self, trace: Trace, steps: int) -> str | None:
        if trace.cost >= self.max_cost:
            return f"cost budget ${self.max_cost:.2f} reached"
        if trace.seconds >= self.max_seconds:
            return f"time budget {self.max_seconds:.0f} s reached"
        if steps >= self.max_steps:
            return f"step limit {self.max_steps} reached"
        return None


def run_with_budget(model: MeteredModel, tools: Sequence[Tool], task: str, system: str, budget: Budget, trace: Trace) -> Run:
    """The chapter 2 loop with one addition: check the budget before every model call."""
    by_name = {t.name: t for t in tools}
    run = Run(task=task, messages=[user(task)])
    while True:
        reason = budget.exceeded(trace, len(run.steps))
        if reason:
            run.stop_reason = f"budget: {reason}"
            return run
        reply = model.chat(run.messages, system=system, tools=[t.spec() for t in tools])
        run.model_calls += 1
        run.messages.append(assistant(reply))
        if not reply.tool_calls:
            run.final = reply.text
            return run
        for tc in reply.tool_calls:
            result, is_error = execute(by_name, tc)
            run.steps.append(Step(len(run.steps) + 1, tc, result, is_error))
            run.messages.append(tool_result(tc, result, is_error))


def stubborn(messages: Sequence[Message], system: str, tools: Sequence[dict]) -> object:
    """A scripted agent that retries a failing lookup for ever."""
    last = messages[-1]
    if last["role"] == "tool" and not last.get("is_error"):
        return "Order A-1002 has shipped."
    return call("lookup_order", order_id="A-1002")


def attempt(budget: Budget) -> None:
    world = HelplineWorld(faults={"lookup_order": 1000})  # the order service is down
    trace = Trace("order service outage", seed=1)
    model = MeteredModel(get_model(ScriptedModel(stubborn, name=LARGE)), trace, LARGE, "high")
    run = run_with_budget(model, metered_tools(world.tools(), trace), "Where is my order A-1002?", SYSTEM_PROMPT, budget, trace)
    if run.stop_reason.startswith("budget"):
        # The loop, not the model, decides what happens when the budget runs out.
        world.escalate_to_human("A-1002", f"agent stopped: {run.stop_reason}")
        run.final = "I couldn't complete this just now, so I've passed it to a colleague who will reply by email."
    print(f"  stop: {run.stop_reason}")
    print(f"  model calls {run.model_calls}, tool calls {len(run.steps)}, {trace.seconds:.1f} s, ${trace.cost:.4f}")
    print(f"  customer sees: {run.final}")
    print(f"  escalations: {[e['reason'] for e in world.escalations]}\n")


def main() -> None:
    print("step limit only (60 steps)")
    attempt(Budget(max_steps=60))
    print("budget: $0.02 and 15 seconds per ticket")
    attempt(Budget(max_cost=0.02, max_seconds=15, max_steps=60))


if __name__ == "__main__":
    main()
