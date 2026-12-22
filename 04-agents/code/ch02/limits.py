"""Two more stop conditions: a token budget and a wall-clock limit.

`run_agent_limited` is agentkit's loop with two checks added before each
model call. It reuses agentkit's `execute`, `Run` and `Step`.

Run from the code/ folder:  python -m ch02.limits
"""

from __future__ import annotations

import time
from typing import Callable, Sequence

from agentkit import Run, Step, Tool, execute, print_run
from common import Message, Model, ScriptedModel, ToolSpec, assistant, call, get_model, tool_result, user
from worlds.helpline import SYSTEM_PROMPT, HelplineWorld


def run_agent_limited(
    model: Model,
    tools: Sequence[Tool],
    task: str,
    system: str = "",
    max_steps: int = 10,
    max_total_tokens: int | None = None,
    max_seconds: float | None = None,
    clock: Callable[[], float] = time.monotonic,
) -> Run:
    by_name = {t.name: t for t in tools}
    specs = [t.spec() for t in tools]
    run = Run(task=task, messages=[user(task)])
    started = clock()
    while True:
        # Checked here, between turns, because every tool call has its result
        # at this point: the conversation is in a state that can be resumed.
        if max_total_tokens is not None and run.input_tokens + run.output_tokens >= max_total_tokens:
            run.stop_reason = "token_budget"
            return run
        if max_seconds is not None and clock() - started >= max_seconds:
            run.stop_reason = "timeout"
            return run
        reply = model.chat(run.messages, system=system, tools=specs)
        run.model_calls += 1
        run.input_tokens += reply.input_tokens
        run.output_tokens += reply.output_tokens
        run.messages.append(assistant(reply))
        if not reply.tool_calls:
            run.final = reply.text
            if reply.stop_reason in ("max_tokens", "refusal"):
                run.stop_reason = reply.stop_reason
            return run
        for tc in reply.tool_calls:
            if len(run.steps) >= max_steps:
                run.messages.append(tool_result(tc, "error: step limit reached, call not run", is_error=True))
                continue
            result, is_error = execute(by_name, tc)
            run.steps.append(Step(len(run.steps) + 1, tc, result, is_error))
            run.messages.append(tool_result(tc, result, is_error))
        if len(run.steps) >= max_steps:
            run.stop_reason = "max_steps"
            return run


class FakeClock:
    """A clock the example controls, so the output is the same on every run."""

    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


def main() -> None:
    clock = FakeClock()

    def browsing(messages: Sequence[Message], system: str, tools: Sequence[ToolSpec]) -> object:
        """A model that keeps reading orders and never answers."""
        clock.now += 4.0  # pretend each model call takes four seconds
        n = sum(1 for m in messages if m["role"] == "tool")
        return call("lookup_order", order_id=f"A-{1001 + n % 10}")

    task = "Have a look through the orders and tell me if anything seems off."
    for label, limits in [
        ("token budget of 5,000", {"max_total_tokens": 5000}),
        ("wall-clock limit of 10 seconds", {"max_seconds": 10.0}),
        ("step limit only", {}),
    ]:
        clock.now = 0.0
        run = run_agent_limited(
            get_model(ScriptedModel(browsing)), HelplineWorld().tools(), task, system=SYSTEM_PROMPT, max_steps=20, clock=clock, **limits
        )
        print(f"{label}: stop={run.stop_reason}  model calls={run.model_calls}  tool calls={len(run.steps)}  "
              f"tokens={run.input_tokens + run.output_tokens}  seconds={clock.now:.0f}")


if __name__ == "__main__":
    main()
