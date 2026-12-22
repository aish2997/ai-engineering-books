"""The agent loop from chapter 2 with a journal, so a run can be resumed.

Differences from `agentkit.run_agent`:

* every message is written to the journal as soon as it exists;
* on start, the loop loads the journal and carries on from where it ends;
* with `keyed=True`, write tools receive an idempotency key that is the
  same on every attempt at the same step.
"""

from __future__ import annotations

import functools
import inspect
from typing import Sequence

from agentkit import Tool, execute
from common import Message, ToolCall, assistant, tool_result, user
from common.llm import Model

from .crash import crash_point
from .journal import Journal


def unanswered(messages: Sequence[Message]) -> list[ToolCall]:
    """Tool calls the model asked for that have no result in the journal yet."""
    answered = {m["tool_call_id"] for m in messages if m["role"] == "tool"}
    last_assistant = next((m for m in reversed(messages) if m["role"] == "assistant"), None)
    calls = last_assistant.get("tool_calls", []) if last_assistant else []
    return [tc for tc in calls if tc.id not in answered]


def with_key(t: Tool, key: str) -> Tool:
    """Bind the idempotency key, if this tool takes one."""
    if "idempotency_key" not in inspect.signature(t.fn).parameters:
        return t
    return Tool(t.name, t.description, t.input_schema, functools.partial(t.fn, idempotency_key=key))


def run_durable(
    model: Model,
    tools: Sequence[Tool],
    task: str,
    journal: Journal,
    run_id: str,
    system: str = "",
    max_steps: int = 10,
    keyed: bool = False,
    log=print,
) -> str:
    done = journal.final(run_id)
    if done is not None:
        log("run already finished; nothing to do")
        return done

    by_name = {t.name: t for t in tools}
    specs = [t.spec() for t in tools]
    messages = journal.load(run_id)
    if messages:
        log(f"resuming from the journal: {len(messages)} messages")
    else:
        messages = [user(task)]
        journal.append(run_id, messages[0])

    while True:
        pending = unanswered(messages)
        if not pending:
            reply = model.chat(messages, system=system, tools=specs)
            messages.append(assistant(reply))
            journal.append(run_id, messages[-1])  # the request is on disk before any tool runs
            crash_point("after_model")
            if not reply.tool_calls:
                journal.finish(run_id, reply.text)
                return reply.text
            pending = reply.tool_calls

        for tc in pending:
            step = sum(m["role"] == "tool" for m in messages) + 1
            if step > max_steps:
                result, is_error = "error: step limit reached, call not run", True
            else:
                key = f"{run_id}:step-{step}"  # same run, same step -> same key, on every attempt
                tool_set = {n: with_key(t, key) for n, t in by_name.items()} if keyed else by_name
                result, is_error = execute(tool_set, tc)
                log(f"step {step}: {tc.name} -> {result[:70]}")
                crash_point(f"after_tool:{tc.name}")  # the tool ran; its result is not yet recorded
            messages.append(tool_result(tc, result, is_error))
            journal.append(run_id, messages[-1])
