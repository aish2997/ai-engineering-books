"""A thin wrapper of your own: one place every model call goes through.

It holds four things and nothing else: the model interface, a retry for
failures of the call itself, one log line per call, and usage totals.
Prompts, parsing and the order of steps stay in the feature's code.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable, Sequence

from common.llm import Message, Model, Reply

TRANSPORT_ERRORS = (TimeoutError, ConnectionError)


@dataclass
class CallRecord:
    purpose: str
    attempt: int
    model: str
    input_tokens: int
    output_tokens: int
    stop_reason: str


@dataclass
class Client:
    model: Model
    max_attempts: int = 3
    log: Callable[[str], None] | None = print
    show_prompts: bool = False
    records: list[CallRecord] = field(default_factory=list)

    def call(self, purpose: str, messages: Sequence[Message], system: str = "", max_tokens: int = 4000) -> Reply:
        """One model call. `purpose` names the step, so the log reads as a story."""
        for attempt in range(1, self.max_attempts + 1):
            try:
                reply = self.model.chat(messages, system=system, max_tokens=max_tokens)
            except TRANSPORT_ERRORS as error:
                self._say(f"[{purpose}] attempt {attempt} failed: {type(error).__name__}")
                if attempt == self.max_attempts:
                    raise
                time.sleep(0.5 * 2 ** (attempt - 1))  # chapter 14 replaces this line with a real policy
                continue
            self.records.append(
                CallRecord(purpose, attempt, reply.model, reply.input_tokens, reply.output_tokens, reply.stop_reason)
            )
            self._say(
                f"[call {len(self.records)}: {purpose}] model={reply.model} in={reply.input_tokens} "
                f"out={reply.output_tokens} stop={reply.stop_reason}"
            )
            if self.show_prompts:
                self._say(f"    system: {system!r}")
                for m in messages:
                    self._say(f"    {m['role']}: {str(m['content'])[:110]!r}...")
            return reply
        raise AssertionError("unreachable")

    def usage(self) -> str:
        total_in = sum(r.input_tokens for r in self.records)
        total_out = sum(r.output_tokens for r in self.records)
        return f"{len(self.records)} model calls, {total_in} input tokens, {total_out} output tokens"

    def _say(self, line: str) -> None:
        if self.log:
            self.log(line)
