"""The failures a model call can raise, with the one fact a caller needs: retry or not.

The names mirror the provider SDKs' exception classes (see the tool walkthrough).
"""
from __future__ import annotations


class ModelError(Exception):
    retryable = False
    status: int | None = None


class ModelTimeout(ModelError):
    """No response within the time allowed."""

    retryable = True


class RateLimited(ModelError):
    """HTTP 429. `retry_after` is the server's instruction, in seconds, when it sent one."""

    retryable = True
    status = 429

    def __init__(self, retry_after: float | None = None) -> None:
        super().__init__(f"rate limited (retry-after: {retry_after})")
        self.retry_after = retry_after


class Overloaded(ModelError):
    """HTTP 529 or 503: the service has no capacity right now."""

    retryable = True
    status = 529


class AuthenticationFailed(ModelError):
    status = 401


class InvalidRequest(ModelError):
    status = 400


class StreamInterrupted(ModelError):
    """The connection dropped after some of the reply had already arrived."""

    retryable = True

    def __init__(self, partial: str) -> None:
        super().__init__("stream interrupted")
        self.partial = partial


class UnusableReply(ModelError):
    """The call succeeded but the reply cannot be used: refusal, truncated, invalid, empty."""

    def __init__(self, problem: str, retryable: bool) -> None:
        super().__init__(problem)
        self.problem = problem
        self.retryable = retryable
