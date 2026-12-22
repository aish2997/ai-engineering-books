"""Falling back to another provider's model. `python -m ch09.fallback` from code/.

The primary model is down for part of the run. The stand-in for a second
provider's model answers the same prompt correctly but formats its reply a
little differently, which is the thing a fallback has to be tested for.
"""

from __future__ import annotations

import json
import re
from typing import Sequence

from common import Message, Reply, ScriptedModel, ToolSpec, get_model

from ch09.tiers import INTENTS, SYSTEM, Ticket, load_tickets, medium, parse


class ProviderDown(Exception):
    """Stands in for a timeout, a 5xx or an 'overloaded' error from a provider."""


class FlakyModel:
    """Wraps a model and fails on the calls numbered in `down` (1-based)."""

    def __init__(self, model, down: range) -> None:
        self.model, self.down, self.n = model, down, 0

    def complete(self, prompt: str, system: str = "", max_tokens: int = 16000) -> Reply:
        self.n += 1
        if self.n in self.down:
            raise ProviderDown(f"call {self.n}: service unavailable")
        return self.model.complete(prompt, system=system, max_tokens=max_tokens)


def other_provider_model():
    """Right answers, different habits: a code fence and human-readable labels."""
    by_text = {t.text: t for t in load_tickets()}

    def policy(messages: Sequence[Message], system: str, tools: Sequence[ToolSpec]) -> str:
        ticket = by_text[str(messages[-1]["content"])]
        label = ticket.intent.replace("_", " ").title()  # "Order Status"
        return "```json\n" + json.dumps({"intent": label, "confidence": 0.9}) + "\n```"

    return get_model(ScriptedModel(policy, name="other-provider-medium"))


def complete_with_fallback(models: list, prompt: str) -> tuple[Reply, int]:
    """Try each model in order. Returns the reply and the index of the model that answered."""
    last_error: Exception | None = None
    for i, model in enumerate(models):
        try:
            return model.complete(prompt, system=SYSTEM, max_tokens=1024), i
        except ProviderDown as error:
            last_error = error
    raise RuntimeError("every model failed") from last_error


def tolerant_parse(text: str) -> str | None:
    """Accept a code fence around the JSON and labels written for people."""
    match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    intent, _ = parse(match.group(0) if match else text)
    if intent:
        return intent
    try:
        label = str(json.loads(match.group(0))["intent"]) if match else ""
    except (ValueError, KeyError):
        return None
    normalised = label.strip().lower().replace(" ", "_")
    return normalised if normalised in INTENTS else None


def run(tickets: list[Ticket], parser) -> tuple[int, int, int]:
    primary = FlakyModel(medium().model, down=range(11, 26))  # calls 11 to 25 fail
    models = [primary, other_provider_model()]
    correct = from_fallback = fallback_correct = 0
    for ticket in tickets:
        reply, used = complete_with_fallback(models, ticket.text)
        ok = parser(reply.text) == ticket.intent
        correct += ok
        if used == 1:
            from_fallback += 1
            fallback_correct += ok
    return correct, from_fallback, fallback_correct


def strict_parse(text: str) -> str | None:
    return parse(text)[0]


def main() -> None:
    tickets = load_tickets()
    print("primary: medium; fallback: a second provider's model; primary is down for calls 11-25\n")
    for name, parser in (("parser written for the primary", strict_parse), ("tolerant parser", tolerant_parse)):
        correct, n_fallback, fallback_correct = run(tickets, parser)
        print(f"{name:<32} correct {correct}/{len(tickets)}   served by fallback {n_fallback}, of which usable {fallback_correct}")


if __name__ == "__main__":
    main()
