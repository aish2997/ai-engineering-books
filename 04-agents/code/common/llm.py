"""One small interface to a language model, with an offline stand-in.

Every example in this book talks to a model through `model.chat(...)`:
you pass the conversation so far and, optionally, the tools the model may
ask for; you get back a `Reply` holding text, tool calls, or both.

Two implementations exist:

* `ScriptedModel` returns replies you programmed. It needs no network and no
  account, and it gives the same output every time, so the output printed in
  the book is the output you get when you run the code.
* `LiveModel` calls a real model through the Anthropic SDK.

`get_model(scripted)` returns the scripted model unless the environment
variable AIBOOK_LIVE=1 is set, in which case it returns a live one.

Messages are plain dicts, in a shape close to what every provider uses:

    {"role": "user", "content": "Where is my order?"}
    {"role": "assistant", "content": "Let me check.", "tool_calls": [ToolCall(...)]}
    {"role": "tool", "tool_call_id": "call_1", "name": "lookup_order", "content": "{...}"}

A tool is described to the model by a dict with `name`, `description` and
`input_schema` (a JSON Schema object).
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Any, Callable, Iterator, Protocol, Sequence

DEFAULT_MODEL = os.environ.get("AIBOOK_MODEL", "claude-opus-5-5")

Message = dict[str, Any]
ToolSpec = dict[str, Any]


@dataclass
class ToolCall:
    """The model asking you to run one tool with these arguments."""

    name: str
    args: dict[str, Any] = field(default_factory=dict)
    id: str = ""


@dataclass
class Reply:
    """What one model call returned, plus the bookkeeping you will need."""

    text: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    model: str = "scripted"
    input_tokens: int = 0
    output_tokens: int = 0
    cached_tokens: int = 0  # input tokens served from the provider's prompt cache
    stop_reason: str = "end_turn"  # "end_turn", "tool_use", "max_tokens" or "refusal"


# --- helpers for building the message list ---------------------------------


def user(text: str) -> Message:
    return {"role": "user", "content": text}


def assistant(reply: Reply) -> Message:
    """Turn a Reply into the message you append to the conversation."""
    message: Message = {"role": "assistant", "content": reply.text}
    if reply.tool_calls:
        message["tool_calls"] = list(reply.tool_calls)
    return message


def tool_result(call: ToolCall, content: str, is_error: bool = False) -> Message:
    """The message that carries a tool's output back to the model."""
    message: Message = {"role": "tool", "tool_call_id": call.id, "name": call.name, "content": content}
    if is_error:
        message["is_error"] = True
    return message


def call(name: str, **args: Any) -> ToolCall:
    """Shorthand for scripts: `call("lookup_order", order_id="A-1001")`."""
    return ToolCall(name=name, args=args)


def estimate_tokens(text: str) -> int:
    """Rough token count: about four characters per token of English text."""
    return len(text) // 4


def _message_text(message: Message) -> str:
    parts = [str(message.get("content", ""))]
    for tc in message.get("tool_calls", []):
        parts.append(f"{tc.name} {json.dumps(tc.args, sort_keys=True)}")
    return "\n".join(parts)


class Model(Protocol):
    def chat(
        self,
        messages: Sequence[Message],
        system: str = "",
        tools: Sequence[ToolSpec] | None = None,
        max_tokens: int = 16000,
    ) -> Reply: ...

    def complete(self, prompt: str, system: str = "", max_tokens: int = 16000) -> Reply: ...


# What a script may return for one turn: plain text, one tool call, several
# tool calls, or a fully built Reply.
Response = str | ToolCall | list[ToolCall] | Reply
Policy = Callable[[Sequence[Message], str, Sequence[ToolSpec]], Response]
Rule = tuple[str, Response]


class ScriptedModel:
    """A fake model whose behaviour you program.

    `script` is one of:

    * a function `(messages, system, tools) -> response`, for behaviour that
      depends on the conversation so far (the usual choice for agents);
    * a list of `(substring, response)` rules, checked in order against the
      system prompt plus the latest message;
    * built with `ScriptedModel.replay([...])`, a fixed list of responses
      returned one per call.

    A response is a string (final text), a `ToolCall`, a list of `ToolCall`s,
    or a `Reply`.
    """

    def __init__(
        self,
        script: Policy | Sequence[Rule],
        default: Response = "I'm not sure.",
        name: str = "scripted",
    ) -> None:
        self.script = script
        self.default = default
        self.name = name
        self.calls: list[dict[str, Any]] = []  # every request, for inspection in tests
        self._next_id = 0

    @classmethod
    def replay(cls, responses: Sequence[Response], name: str = "scripted") -> "ScriptedModel":
        """A model that returns `responses` in order, then the default."""
        queue = list(responses)

        def policy(messages: Sequence[Message], system: str, tools: Sequence[ToolSpec]) -> Response:
            return queue.pop(0) if queue else "I have nothing more to say."

        return cls(policy, name=name)

    def chat(
        self,
        messages: Sequence[Message],
        system: str = "",
        tools: Sequence[ToolSpec] | None = None,
        max_tokens: int = 16000,
    ) -> Reply:
        tools = list(tools or [])
        self.calls.append({"messages": list(messages), "system": system, "tools": tools})
        if callable(self.script):
            response = self.script(messages, system, tools)
        else:
            latest = _message_text(messages[-1]) if messages else ""
            haystack = f"{system}\n{latest}".lower()
            response = next(
                (resp for needle, resp in self.script if needle.lower() in haystack),
                self.default,
            )
        reply = self._to_reply(response)
        prompt_text = system + "".join(_message_text(m) for m in messages) + json.dumps(tools)
        reply.input_tokens = reply.input_tokens or estimate_tokens(prompt_text)
        reply.output_tokens = reply.output_tokens or estimate_tokens(
            reply.text + "".join(json.dumps(tc.args) + tc.name for tc in reply.tool_calls)
        )
        return reply

    def complete(self, prompt: str, system: str = "", max_tokens: int = 16000) -> Reply:
        return self.chat([user(prompt)], system=system, max_tokens=max_tokens)

    def stream(
        self,
        messages: Sequence[Message],
        system: str = "",
        tools: Sequence[ToolSpec] | None = None,
        max_tokens: int = 16000,
    ) -> Iterator[str]:
        """Yield the reply's text a word at a time; the full Reply is then in `last_reply`."""
        reply = self.chat(messages, system=system, tools=tools, max_tokens=max_tokens)
        self.last_reply = reply
        words = reply.text.split(" ")
        for i, word in enumerate(words):
            yield word if i == len(words) - 1 else word + " "

    def _to_reply(self, response: Response) -> Reply:
        if isinstance(response, Reply):
            reply = Reply(**{**response.__dict__, "tool_calls": list(response.tool_calls)})
        elif isinstance(response, ToolCall):
            reply = Reply(tool_calls=[response])
        elif isinstance(response, list):
            reply = Reply(tool_calls=list(response))
        else:
            reply = Reply(text=str(response))
        # Give every tool call a fresh id, the way a real API does.
        fresh = []
        for tc in reply.tool_calls:
            self._next_id += 1
            fresh.append(ToolCall(name=tc.name, args=dict(tc.args), id=tc.id or f"call_{self._next_id}"))
        reply.tool_calls = fresh
        if reply.tool_calls and reply.stop_reason == "end_turn":
            reply.stop_reason = "tool_use"
        if reply.model == "scripted":
            reply.model = self.name
        return reply


class LiveModel:
    """A real model, called through the Anthropic SDK."""

    def __init__(self, model: str = DEFAULT_MODEL) -> None:
        import anthropic  # imported here so offline runs need no SDK installed

        self.client = anthropic.Anthropic()
        self.model = model

    def _request(self, messages: Sequence[Message], system: str, tools: Sequence[ToolSpec] | None, max_tokens: int) -> dict:
        kwargs: dict[str, Any] = {
            "model": self.model,
            "max_tokens": max_tokens,
            "messages": _to_anthropic(messages),
            # `fallbacks="default"` asks the API to re-run the request on
            # another model if this one declines it for safety reasons.
            "betas": ["server-side-fallback-2026-07-01"],
            "fallbacks": "default",
        }
        if system:
            kwargs["system"] = system
        if tools:
            kwargs["tools"] = list(tools)
        return kwargs

    def chat(
        self,
        messages: Sequence[Message],
        system: str = "",
        tools: Sequence[ToolSpec] | None = None,
        max_tokens: int = 16000,
    ) -> Reply:
        response = self.client.beta.messages.create(**self._request(messages, system, tools, max_tokens))
        return _from_anthropic(response)

    def complete(self, prompt: str, system: str = "", max_tokens: int = 16000) -> Reply:
        return self.chat([user(prompt)], system=system, max_tokens=max_tokens)

    def stream(
        self,
        messages: Sequence[Message],
        system: str = "",
        tools: Sequence[ToolSpec] | None = None,
        max_tokens: int = 16000,
    ) -> Iterator[str]:
        with self.client.beta.messages.stream(**self._request(messages, system, tools, max_tokens)) as stream:
            yield from stream.text_stream
            self.last_reply = _from_anthropic(stream.get_final_message())


def _to_anthropic(messages: Sequence[Message]) -> list[dict]:
    """Convert the book's message dicts to the Anthropic Messages API shape.

    Tool results travel in a user message, and several results in a row must
    share one message.
    """
    out: list[dict] = []
    for m in messages:
        if m["role"] == "tool":
            block = {"type": "tool_result", "tool_use_id": m["tool_call_id"], "content": m["content"]}
            if m.get("is_error"):
                block["is_error"] = True
            if out and out[-1]["role"] == "user" and isinstance(out[-1]["content"], list):
                out[-1]["content"].append(block)
            else:
                out.append({"role": "user", "content": [block]})
        elif m["role"] == "assistant":
            blocks: list[dict] = []
            if m.get("content"):
                blocks.append({"type": "text", "text": m["content"]})
            for tc in m.get("tool_calls", []):
                blocks.append({"type": "tool_use", "id": tc.id, "name": tc.name, "input": tc.args})
            out.append({"role": "assistant", "content": blocks})
        else:
            out.append({"role": "user", "content": m["content"]})
    return out


def _from_anthropic(response: Any) -> Reply:
    text = "".join(b.text for b in response.content if b.type == "text")
    calls = [ToolCall(name=b.name, args=dict(b.input), id=b.id) for b in response.content if b.type == "tool_use"]
    usage = response.usage
    return Reply(
        text=text,
        tool_calls=calls,
        model=response.model,
        input_tokens=usage.input_tokens,
        output_tokens=usage.output_tokens,
        cached_tokens=getattr(usage, "cache_read_input_tokens", 0) or 0,
        stop_reason=response.stop_reason or "end_turn",
    )


def get_model(scripted: Model, live_model: str = DEFAULT_MODEL) -> Model:
    """Return `scripted` unless AIBOOK_LIVE=1, then return a live model."""
    if os.environ.get("AIBOOK_LIVE") == "1":
        return LiveModel(live_model)
    return scripted
