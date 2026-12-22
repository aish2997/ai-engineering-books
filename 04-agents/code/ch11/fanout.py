"""agentkit's loop with one change: tool calls made in the same turn run at the same time.

`run_agent` runs a turn's tool calls one after another. When each call is a
sub-agent that takes a minute, that wastes the main benefit of fanning out.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from typing import Sequence

from agentkit import Run, Step, Tool, execute
from common import assistant, tool_result, user
from common.llm import Model


def run_agent_parallel(model: Model, tools: Sequence[Tool], task: str, system: str = "", max_steps: int = 10, max_workers: int = 4) -> Run:
    by_name = {t.name: t for t in tools}
    specs = [t.spec() for t in tools]
    run = Run(task=task, messages=[user(task)])
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        while True:
            reply = model.chat(run.messages, system=system, tools=specs)
            run.model_calls += 1
            run.input_tokens += reply.input_tokens
            run.output_tokens += reply.output_tokens
            run.messages.append(assistant(reply))
            if not reply.tool_calls:
                run.final = reply.text
                return run
            allowed = reply.tool_calls[: max(0, max_steps - len(run.steps))]
            # map() returns results in the order of the calls, whichever finishes first.
            outcomes = list(pool.map(lambda tc: execute(by_name, tc), allowed))
            for tc, (result, is_error) in zip(allowed, outcomes):
                run.steps.append(Step(len(run.steps) + 1, tc, result, is_error))
                run.messages.append(tool_result(tc, result, is_error))
            for tc in reply.tool_calls[len(allowed):]:
                run.messages.append(tool_result(tc, "error: step limit reached, call not run", is_error=True))
            if len(run.steps) >= max_steps:
                run.stop_reason = "max_steps"
                return run
