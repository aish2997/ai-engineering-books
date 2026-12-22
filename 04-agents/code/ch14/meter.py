"""Give a scripted agent run a clock and a bill.

The scripted model answers instantly and costs nothing, so this module
simulates both. `MeteredModel` wraps any model and `metered_tools` wraps any
tool list; every call becomes a `Span` on a shared `Trace`, with a duration
and a cost.

* Prices are real: Anthropic's published API prices, checked on the date below.
* Durations are the book's illustration. The speed table and the tool
  latencies are invented to be plausible; they are not measurements of any
  model or service. With AIBOOK_LIVE=1 the model spans use the wall clock.
"""

from __future__ import annotations

import json
import os
import random
import time
from dataclasses import dataclass, field
from typing import Any, Sequence

from agentkit import Tool
from common.llm import Message, Model, Reply, ToolSpec, estimate_tokens

LARGE = "claude-opus-5-5"
SMALL = "claude-haiku-5-5"


@dataclass(frozen=True)
class Price:
    """US dollars per million tokens."""

    input: float
    output: float
    cache_write: float  # writing a prefix to the 5-minute cache: 1.25x input
    cache_read: float


# Source: https://platform.claude.com/docs/en/about-claude/pricing
PRICES_CHECKED = "2026-12-01"
PRICES: dict[str, Price] = {
    "claude-opus-5-5": Price(input=4.00, output=20.00, cache_write=5.00, cache_read=0.20),
    "claude-sonnet-5-5": Price(input=2.00, output=10.00, cache_write=2.50, cache_read=0.10),
    "claude-haiku-5-5": Price(input=0.10, output=0.50, cache_write=0.125, cache_read=0.01),
}
BATCH_DISCOUNT = 0.5  # the Batch API halves input and output prices


@dataclass(frozen=True)
class Speed:
    """How fast a simulated model is. Illustration only."""

    base: float  # seconds of fixed overhead per call (network, queueing)
    input_tps: float  # input tokens read per second before the first output token
    output_tps: float  # output tokens written per second


SPEEDS: dict[str, Speed] = {
    LARGE: Speed(base=0.9, input_tps=5000, output_tps=45),
    "claude-sonnet-5-5": Speed(base=0.6, input_tps=8000, output_tps=80),
    SMALL: Speed(base=0.35, input_tps=12000, output_tps=160),
}
CACHED_INPUT_SPEEDUP = 10  # cached tokens are "read" this much faster (illustration)
MIN_CACHE_TOKENS = 512  # shorter prompts are not cached at all (these three models, same source and date)

# Reasoning effort: extra tokens the model spends thinking before it answers.
# They are billed as output tokens and they take time to generate.
THINKING_TOKENS = {"low": 20, "medium": 70, "high": 160}

# Seconds per tool call (illustration). The refund goes to a payment provider.
TOOL_SECONDS = {
    "lookup_order": 0.35, "list_orders": 0.5, "get_policy": 0.15, "issue_refund": 1.4,
    "cancel_order": 0.6, "update_address": 0.5, "escalate_to_human": 0.7,
}


@dataclass
class Span:
    """One timed, costed piece of work inside a run."""

    kind: str  # "model" or "tool"
    name: str
    start: float
    end: float
    input_tokens: int = 0  # all input tokens, cached or not
    cached_tokens: int = 0  # the part read from the prompt cache
    written_tokens: int = 0  # the part written to the prompt cache
    output_tokens: int = 0  # includes thinking tokens
    cost: float = 0.0
    first_text: float | None = None  # clock time of the first visible text token
    note: str = ""

    @property
    def seconds(self) -> float:
        return self.end - self.start


@dataclass
class Trace:
    """All spans of one run, on one simulated clock."""

    name: str
    seed: int = 0
    parallel: bool = False  # does the harness run one turn's tool calls at the same time?
    spans: list[Span] = field(default_factory=list)
    clock: float = 0.0

    def __post_init__(self) -> None:
        self._rng = random.Random(self.seed)
        self._turn_start = 0.0

    def jitter(self, slow_tail: bool = False) -> float:
        """A multiplier so that no two calls take exactly the same time."""
        factor = self._rng.uniform(0.85, 1.25)
        if slow_tail and self._rng.random() < 0.06:  # now and then a tool call is very slow
            factor *= 5
        return factor

    def add_model(self, span: Span) -> None:
        self.spans.append(span)
        self.clock = span.end
        self._turn_start = span.end

    def add_tool(self, name: str, seconds: float) -> None:
        # In parallel mode every tool call of a turn starts when the model's
        # reply arrived, so the turn takes as long as its slowest call.
        start = self._turn_start if self.parallel else self.clock
        span = Span("tool", name, start, start + seconds)
        self.spans.append(span)
        self.clock = max(self.clock, span.end)

    # --- totals -------------------------------------------------------------

    @property
    def seconds(self) -> float:
        return self.clock

    @property
    def cost(self) -> float:
        return sum(s.cost for s in self.spans)

    @property
    def first_text(self) -> float:
        """When the user first sees any text from the agent."""
        return next((s.first_text for s in self.spans if s.first_text is not None), self.clock)

    def total(self, kind: str, attr: str) -> float:
        return sum(getattr(s, attr) for s in self.spans if s.kind == kind)


class PromptCache:
    """Remembers which (model, system prompt, tool list) prefixes are warm."""

    def __init__(self) -> None:
        self.warm: set[tuple[str, int]] = set()


def cost_of(model: str, uncached: int, written: int, cached: int, output: int, batch: bool = False) -> float:
    p = PRICES[model]
    dollars = (uncached * p.input + written * p.cache_write + cached * p.cache_read + output * p.output) / 1_000_000
    return dollars * (BATCH_DISCOUNT if batch else 1.0)


class MeteredModel:
    """Wrap a model so that every call lands on the trace with time and cost."""

    def __init__(self, inner: Model, trace: Trace, model: str = LARGE, effort: str = "high",
                 cache: PromptCache | None = None, label: str = "", visible: bool = True) -> None:
        self.inner, self.trace, self.model, self.effort, self.cache = inner, trace, model, effort, cache
        self.label = label or model
        self.visible = visible  # is this model's text shown to the user? (a router's is not)
        self._previous_input = 0  # input tokens of this run's previous call

    def chat(self, messages: Sequence[Message], system: str = "", tools: Sequence[ToolSpec] | None = None,
             max_tokens: int = 16000) -> Reply:
        began = time.perf_counter()
        reply = self.inner.chat(messages, system=system, tools=tools, max_tokens=max_tokens)
        live = os.environ.get("AIBOOK_LIVE") == "1"
        thinking = 0 if live else THINKING_TOKENS[self.effort]
        reply.output_tokens += thinking

        cached = written = 0
        if live:
            cached = reply.cached_tokens
        elif self.cache is not None and reply.input_tokens >= MIN_CACHE_TOKENS:
            # Prefix caching: what the previous call sent is this call's prefix.
            # On the first call of a run only the static part (system + tools)
            # can be warm, and only if an earlier run used the same one.
            static = estimate_tokens(system + json.dumps(list(tools or [])))
            key = (self.model, hash(system + json.dumps(list(tools or []))))
            cached = self._previous_input or (static if key in self.cache.warm else 0)
            written = reply.input_tokens - cached
            self.cache.warm.add(key)
            reply.cached_tokens = cached
        self._previous_input = reply.input_tokens
        uncached = reply.input_tokens - cached - written

        speed = SPEEDS[self.model]
        visible = reply.output_tokens - thinking
        if live:
            total = time.perf_counter() - began
            to_first_text = total  # a non-streaming call shows nothing until it ends
        else:
            reading = (uncached + written) / speed.input_tps + cached / (speed.input_tps * CACHED_INPUT_SPEEDUP)
            j = self.trace.jitter()
            to_first_text = (speed.base + reading + thinking / speed.output_tps) * j
            total = to_first_text + visible / speed.output_tps * j

        start = self.trace.clock
        self.trace.add_model(Span(
            "model", self.label, start, start + total,
            input_tokens=reply.input_tokens, cached_tokens=cached, written_tokens=written,
            output_tokens=reply.output_tokens,
            cost=cost_of(self.model, uncached, written, cached, reply.output_tokens),
            first_text=start + to_first_text if reply.text and self.visible else None,
            note=", ".join(tc.name for tc in reply.tool_calls) or "final answer",
        ))
        return reply

    def complete(self, prompt: str, system: str = "", max_tokens: int = 16000) -> Reply:
        return self.chat([{"role": "user", "content": prompt}], system=system, max_tokens=max_tokens)


def metered_tools(tools: Sequence[Tool], trace: Trace) -> list[Tool]:
    """The same tools, each call recorded on the trace with a simulated duration."""

    def wrap(t: Tool) -> Tool:
        def timed(**args: Any) -> Any:
            trace.add_tool(t.name, TOOL_SECONDS.get(t.name, 0.3) * trace.jitter(slow_tail=True))
            return t.fn(**args)

        return Tool(t.name, t.description, t.input_schema, timed)

    return [wrap(t) for t in tools]


def percentile(values: Sequence[float], p: float) -> float:
    """Nearest-rank percentile: the smallest value with at least p% of the data at or below it."""
    ordered = sorted(values)
    rank = max(1, -(-len(ordered) * p // 100))  # ceil without importing math
    return ordered[int(rank) - 1]
