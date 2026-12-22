"""agentkit: the small agent loop this book builds in chapter 2.

Three ideas, and nothing else:

* a `Tool` is a Python function plus the description the model reads;
* `run_agent` is the loop: ask the model, run the tools it asks for, feed
  the results back, repeat until it answers in text or a limit is hit;
* a `Run` records everything that happened, so you can print it, test it
  and measure it.

Later chapters add planning, memory, approvals and durability on top of
this file without changing it.
"""

from __future__ import annotations

import inspect
import json
import types
import typing
from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

from common.llm import Message, Model, Reply, ToolCall, ToolSpec, assistant, tool_result, user


class ToolError(Exception):
    """Raise inside a tool to send the model an error message it can act on."""


@dataclass
class Tool:
    name: str
    description: str
    input_schema: dict[str, Any]
    fn: Callable[..., Any]

    def spec(self) -> ToolSpec:
        """The part of the tool the model sees."""
        return {"name": self.name, "description": self.description, "input_schema": self.input_schema}


_JSON_TYPES: dict[Any, str] = {str: "string", int: "integer", float: "number", bool: "boolean", list: "array", dict: "object"}


def _json_type(annotation: Any) -> dict[str, Any]:
    origin = typing.get_origin(annotation)
    if origin in (typing.Union, types.UnionType):  # Optional[X] / X | None
        inner = [a for a in typing.get_args(annotation) if a is not type(None)]
        return _json_type(inner[0]) if inner else {}
    if origin is typing.Literal:
        return {"type": "string", "enum": list(typing.get_args(annotation))}
    if origin in (list, dict):
        return {"type": _JSON_TYPES[origin]}
    return {"type": _JSON_TYPES[annotation]} if annotation in _JSON_TYPES else {}


def tool(fn: Callable[..., Any] | None = None, *, name: str | None = None, description: str | None = None) -> Any:
    """Turn a typed function into a `Tool`.

    The tool's name is the function name, its description is the docstring,
    and its input schema comes from the type hints. Parameters with a default
    value are optional.
    """

    def build(f: Callable[..., Any]) -> Tool:
        hints = typing.get_type_hints(f)
        properties: dict[str, Any] = {}
        required: list[str] = []
        for pname, param in inspect.signature(f).parameters.items():
            properties[pname] = _json_type(hints.get(pname, str))
            if param.default is inspect.Parameter.empty:
                required.append(pname)
        schema = {"type": "object", "properties": properties, "required": required}
        return Tool(name or f.__name__, description or inspect.getdoc(f) or "", schema, f)

    return build(fn) if fn is not None else build


@dataclass
class Step:
    """One tool call and what came back."""

    index: int
    call: ToolCall
    result: str
    is_error: bool = False


@dataclass
class Run:
    """Everything that happened in one agent run."""

    task: str
    messages: list[Message] = field(default_factory=list)
    steps: list[Step] = field(default_factory=list)
    final: str = ""
    stop_reason: str = "final"  # "final", "max_steps", "max_tokens" or "refusal"
    model_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0

    def tool_names(self) -> list[str]:
        return [s.call.name for s in self.steps]


def _check_args(t: Tool, args: dict[str, Any]) -> str | None:
    """Return a problem with `args`, or None. Only the cheap checks."""
    props = t.input_schema.get("properties", {})
    missing = [p for p in t.input_schema.get("required", []) if p not in args]
    if missing:
        return f"missing required argument(s): {', '.join(missing)}"
    unknown = [a for a in args if a not in props]
    if unknown:
        return f"unknown argument(s): {', '.join(unknown)}; expected {', '.join(props) or 'none'}"
    return None


def execute(tools: dict[str, Tool], tc: ToolCall) -> tuple[str, bool]:
    """Run one tool call. Returns (result text, is_error).

    Nothing a tool does can crash the loop: every failure becomes text the
    model reads on its next turn.
    """
    t = tools.get(tc.name)
    if t is None:
        return f"error: unknown tool {tc.name!r}; available: {', '.join(tools)}", True
    problem = _check_args(t, tc.args)
    if problem:
        return f"error: {problem}", True
    try:
        result = t.fn(**tc.args)
    except ToolError as exc:
        return f"error: {exc}", True
    except Exception as exc:  # a bug or outage in the tool, not the model's fault
        return f"error: {type(exc).__name__}: {exc}", True
    return (result if isinstance(result, str) else json.dumps(result, default=str)), False


def run_agent(
    model: Model,
    tools: Sequence[Tool],
    task: str,
    system: str = "",
    max_steps: int = 10,
    messages: Sequence[Message] | None = None,
    on_step: Callable[[Step], None] | None = None,
) -> Run:
    """The agent loop.

    `messages` lets you continue an earlier conversation; `task` is appended
    as the next user message. `max_steps` caps the number of tool calls.
    """
    by_name = {t.name: t for t in tools}
    specs = [t.spec() for t in tools]
    run = Run(task=task, messages=[*(messages or []), user(task)])
    while True:
        reply: Reply = model.chat(run.messages, system=system, tools=specs)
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
                # Every tool call must get a result, even when we stop.
                run.messages.append(tool_result(tc, "error: step limit reached, call not run", is_error=True))
                continue
            result, is_error = execute(by_name, tc)
            step = Step(len(run.steps) + 1, tc, result, is_error)
            run.steps.append(step)
            run.messages.append(tool_result(tc, result, is_error))
            if on_step:
                on_step(step)
        if len(run.steps) >= max_steps:
            run.stop_reason = "max_steps"
            return run


def print_run(run: Run, width: int = 100) -> None:
    """Print a run as a readable transcript."""

    def clip(text: str) -> str:
        text = " ".join(text.split())
        return text if len(text) <= width else text[: width - 3] + "..."

    print(f"task: {clip(run.task)}")
    for step in run.steps:
        args = ", ".join(f"{k}={v!r}" for k, v in step.call.args.items())
        mark = "!" if step.is_error else " "
        print(f"  {step.index:>2}{mark} {step.call.name}({args})")
        print(f"       -> {clip(step.result)}")
    print(f"final: {clip(run.final) if run.final else '(none)'}")
    print(
        f"stop: {run.stop_reason} | model calls: {run.model_calls} | tool calls: {len(run.steps)} "
        f"| tokens in/out: {run.input_tokens}/{run.output_tokens}"
    )
