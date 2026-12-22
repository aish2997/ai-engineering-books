"""Simulated behaviour the shared scripted model does not have.

* `CappedModel` enforces `max_tokens`, the way a real API does.
* `FlakyModel` raises the errors a real API returns, in an order you choose,
  and rejects prompts longer than a context window you set.
* The exception classes mirror the ones the provider SDKs raise.
"""

from __future__ import annotations

from typing import Any, Sequence

from common import Message, Reply, ToolSpec, estimate_tokens, user

CHARS_PER_TOKEN = 4  # the same rough ratio `estimate_tokens` uses


class ModelError(Exception):
    """Base class: the API answered with an error instead of a reply."""

    status = 500
    retryable = False


class AuthenticationError(ModelError):
    status = 401


class InvalidRequestError(ModelError):
    status = 400


class ContextTooLongError(InvalidRequestError):
    pass


class RateLimitError(ModelError):
    status = 429
    retryable = True

    def __init__(self, message: str, retry_after: float | None = None) -> None:
        super().__init__(message)
        self.retry_after = retry_after  # seconds, from the `retry-after` header


class OverloadedError(ModelError):
    status = 529
    retryable = True


class _Wrapper:
    def __init__(self, inner: Any) -> None:
        self.inner = inner

    def complete(self, prompt: str, system: str = "", max_tokens: int = 16000) -> Reply:
        return self.chat([user(prompt)], system=system, max_tokens=max_tokens)


class CappedModel(_Wrapper):
    """Stops the reply at `max_tokens` output tokens and reports why it stopped."""

    def chat(
        self,
        messages: Sequence[Message],
        system: str = "",
        tools: Sequence[ToolSpec] | None = None,
        max_tokens: int = 16000,
    ) -> Reply:
        reply = self.inner.chat(messages, system=system, tools=tools, max_tokens=max_tokens)
        if reply.output_tokens > max_tokens:
            reply.text = reply.text[: max_tokens * CHARS_PER_TOKEN]
            reply.output_tokens = max_tokens
            reply.stop_reason = "max_tokens"
        return reply


class FlakyModel(_Wrapper):
    """Raises the queued errors, one per call, then behaves normally.

    `failures` is a list of exceptions (or None for "this call succeeds").
    `context_window` is the largest prompt, in estimated tokens, it accepts.
    """

    def __init__(self, inner: Any, failures: Sequence[ModelError | None] = (), context_window: int = 1_000_000) -> None:
        super().__init__(inner)
        self.failures = list(failures)
        self.context_window = context_window
        self.attempts = 0

    def chat(
        self,
        messages: Sequence[Message],
        system: str = "",
        tools: Sequence[ToolSpec] | None = None,
        max_tokens: int = 16000,
    ) -> Reply:
        self.attempts += 1
        if not messages:
            raise InvalidRequestError("messages: at least one message is required")
        prompt_tokens = estimate_tokens(system + "".join(str(m.get("content", "")) for m in messages))
        if prompt_tokens > self.context_window:
            raise ContextTooLongError(f"prompt is too long: {prompt_tokens} tokens > {self.context_window} maximum")
        failure = self.failures.pop(0) if self.failures else None
        if failure is not None:
            raise failure
        return self.inner.chat(messages, system=system, tools=tools, max_tokens=max_tokens)
