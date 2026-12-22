"""The agent loop from chapter 2 with two hooks for managing context.

`run_agent` in agentkit sends the whole message list every time. This version
lets you change what is sent:

* `compact(history)` may replace the working history itself (for example with
  a summary plus the recent turns). What it returns is what the run keeps.
* `view(history)` returns the messages to send for this one call, leaving the
  history untouched (for example with old tool results blanked).

It also records, for every model call, the tokens sent and the request as a
list of text blocks, which the cache accounting in `caching.py` reads.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Callable, Sequence

from agentkit import Run, Step, Tool, execute
from common import Message, Model, assistant, estimate_tokens, tool_result, user

Transform = Callable[[list[Message]], list[Message]]


def render(message: Message) -> str:
    """One message as the text the model is charged for."""
    parts = [str(message.get("content", ""))]
    parts += [f"{tc.name} {json.dumps(tc.args, sort_keys=True)}" for tc in message.get("tool_calls", [])]
    return "\n".join(parts)


def count_tokens(messages: Sequence[Message]) -> int:
    return estimate_tokens("".join(render(m) for m in messages))


@dataclass
class CallRecord:
    """One model call: how much went in, and the request as blocks of text."""

    number: int
    input_tokens: int
    output_tokens: int
    blocks: list[str]  # [tool definitions, system prompt, message 1, message 2, ...]


@dataclass
class ContextRun:
    run: Run
    calls: list[CallRecord] = field(default_factory=list)
    extra_input_tokens: int = 0  # spent outside the loop, e.g. on summaries
    extra_output_tokens: int = 0

    @property
    def peak(self) -> int:
        return max(c.input_tokens for c in self.calls)

    @property
    def total_input(self) -> int:
        return sum(c.input_tokens for c in self.calls) + self.extra_input_tokens

    @property
    def total_output(self) -> int:
        return sum(c.output_tokens for c in self.calls) + self.extra_output_tokens


def run_with_context(
    model: Model,
    tools: Sequence[Tool],
    task: str,
    system: str = "",
    max_steps: int = 50,
    view: Transform | None = None,
    compact: Transform | None = None,
) -> ContextRun:
    by_name = {t.name: t for t in tools}
    specs = [t.spec() for t in tools]
    run = Run(task=task, messages=[user(task)])
    out = ContextRun(run)
    while True:
        if compact:
            run.messages = compact(run.messages)
        sent = view(run.messages) if view else run.messages
        reply = model.chat(sent, system=system, tools=specs)
        out.calls.append(CallRecord(len(out.calls) + 1, reply.input_tokens, reply.output_tokens, [json.dumps(specs), system, *map(render, sent)]))
        run.model_calls += 1
        run.input_tokens += reply.input_tokens
        run.output_tokens += reply.output_tokens
        run.messages.append(assistant(reply))
        if not reply.tool_calls:
            run.final = reply.text
            return out
        for tc in reply.tool_calls:
            if len(run.steps) >= max_steps:
                run.messages.append(tool_result(tc, "error: step limit reached, call not run", is_error=True))
                continue
            result, is_error = execute(by_name, tc)
            run.steps.append(Step(len(run.steps) + 1, tc, result, is_error))
            run.messages.append(tool_result(tc, result, is_error))
        if len(run.steps) >= max_steps:
            run.stop_reason = "max_steps"
            return out
