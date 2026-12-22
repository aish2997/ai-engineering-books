"""One small interface to a language model, with an offline stand-in.

Every example in this book talks to a model through `model.complete(...)`.
Two implementations exist:

* `ScriptedModel` returns canned replies. It needs no network and no account,
  and it gives the same output every time, so the numbers printed in the book
  are the numbers you get when you run the code.
* `LiveModel` calls a real model through the Anthropic SDK.

`get_model(scripted)` returns the scripted model unless the environment
variable EVALBOOK_LIVE=1 is set, in which case it returns a live one.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Callable, Protocol, Sequence

DEFAULT_MODEL = os.environ.get("EVALBOOK_MODEL", "claude-opus-5-5")


@dataclass
class Reply:
    """What a model call returned, plus the bookkeeping evals care about."""

    text: str
    model: str = "scripted"
    input_tokens: int = 0
    output_tokens: int = 0
    stop_reason: str = "end_turn"


class Model(Protocol):
    def complete(self, prompt: str, system: str = "", max_tokens: int = 16000) -> Reply: ...


Rule = tuple[str, str]


class ScriptedModel:
    """A fake model: looks for a known substring in the prompt and replies.

    `rules` is either a list of (substring, reply) pairs, checked in order
    against the system prompt plus the user prompt, or a function
    `(prompt, system) -> reply text` for anything more involved.
    """

    def __init__(
        self,
        rules: Sequence[Rule] | Callable[[str, str], str],
        default: str = "I'm not sure.",
        name: str = "scripted",
    ) -> None:
        self.rules = rules
        self.default = default
        self.name = name
        self.calls: list[tuple[str, str]] = []

    def complete(self, prompt: str, system: str = "", max_tokens: int = 16000) -> Reply:
        self.calls.append((prompt, system))
        if callable(self.rules):
            text = self.rules(prompt, system)
        else:
            haystack = f"{system}\n{prompt}".lower()
            text = next(
                (reply for needle, reply in self.rules if needle.lower() in haystack),
                self.default,
            )
        # Rough token counts (about four characters per token) so that cost
        # examples have something to add up.
        return Reply(
            text=text,
            model=self.name,
            input_tokens=(len(prompt) + len(system)) // 4,
            output_tokens=len(text) // 4,
        )


class LiveModel:
    """A real model, called through the Anthropic SDK."""

    def __init__(self, model: str = DEFAULT_MODEL) -> None:
        import anthropic  # imported here so offline runs need no SDK installed

        self._anthropic = anthropic
        self.client = anthropic.Anthropic()
        self.model = model

    def complete(self, prompt: str, system: str = "", max_tokens: int = 16000) -> Reply:
        kwargs: dict = {}
        if system:
            kwargs["system"] = system
        # `fallbacks="default"` asks the API to re-run the request on another
        # model if this one declines it for safety reasons.
        response = self.client.beta.messages.create(
            model=self.model,
            max_tokens=max_tokens,
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
            messages=[{"role": "user", "content": prompt}],
            **kwargs,
        )
        if response.stop_reason == "refusal":
            text = ""
        else:
            text = "".join(b.text for b in response.content if b.type == "text")
        return Reply(
            text=text,
            model=response.model,
            input_tokens=response.usage.input_tokens,
            output_tokens=response.usage.output_tokens,
            stop_reason=response.stop_reason or "end_turn",
        )


def get_model(scripted: Model, live_model: str = DEFAULT_MODEL) -> Model:
    """Return `scripted` unless EVALBOOK_LIVE=1, then return a live model."""
    if os.environ.get("EVALBOOK_LIVE") == "1":
        return LiveModel(live_model)
    return scripted
