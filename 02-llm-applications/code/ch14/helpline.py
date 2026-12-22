"""Helpline's chat endpoint, before and after the outage review."""
from __future__ import annotations

import random
from dataclasses import dataclass, field

from ch14.clock import SimClock
from ch14.errors import ModelError, UnusableReply
from ch14.faulty import FaultyModel
from ch14.resilient import CircuitBreaker, RetryBudget, RetryPolicy, call_with_retry, check_reply
from common.llm import ScriptedModel, user

SYSTEM = "You are Helpline, the support assistant for an online electronics shop. Answer from the shop policy."

POLICY_ANSWERS = [  # the shop policy; also the script for the offline model
    ("restocking", "Opened items can be returned within 30 days of delivery with a 15% restocking fee."),
    ("opened", "Opened items can be returned within 30 days of delivery with a 15% restocking fee."),
    ("refund", "Refunds arrive within 5 business days. Refunds over $200 need a human agent's approval."),
    ("return", "You can return an item within 30 days of delivery. Unopened items are refunded in full."),
    ("express", "Express shipping takes 1-2 business days and costs $14.99."),
    ("ship", "Standard shipping takes 3-5 business days and costs $4.99; it is free on orders over $50."),
    ("warranty", "Every product has a 12-month warranty against defects. Accidental damage is not covered."),
    ("cancel", "You can cancel an order while its status is 'processing', under Account > Orders."),
]

QUESTIONS = [
    "How long does a refund take?",
    "Can I return headphones I already opened?",
    "How much is express shipping?",
    "Is shipping free on a $60 order?",
    "My laptop screen cracked when I dropped it. Is that under warranty?",
    "Can I cancel my order?",
    "What is the restocking fee?",
    "My order A-1001 arrived with the wrong charger. What now?",
]

HANDOFF = (
    "Our assistant is unavailable right now. I have saved your question and a support agent "
    "will reply by email. You can also check your order under Account > Orders."
)


def scripted_helpline(name: str = "scripted") -> ScriptedModel:
    return ScriptedModel(POLICY_ANSWERS, default="Please contact support with your order number so an agent can help.", name=name)


def faq_answer(question: str) -> str | None:
    """Degraded mode: answer the commonest policy questions with no model at all."""
    q = question.lower()
    return next((f"From our policy page: {text}" for key, text in POLICY_ANSWERS if key in q), None)


@dataclass
class Outcome:
    text: str
    source: str  # "primary", "fallback", "faq", "handoff" or "error"
    seconds: float = 0.0


class NaiveHelpline:
    """Before: the SDK defaults and nothing else. A 10-minute timeout and two quick retries."""

    def __init__(self, primary: FaultyModel, clock: SimClock) -> None:
        self.primary, self.clock = primary, clock

    def answer(self, question: str) -> Outcome:
        for attempt in range(1, 4):
            try:
                reply = self.primary.chat([user(question)], system=SYSTEM)
                return Outcome(reply.text, "primary")
            except ModelError as error:
                if not error.retryable or attempt == 3:
                    return Outcome("Something went wrong. Please try again.", "error")
                self.clock.sleep(0.5 * attempt)
        raise AssertionError("unreachable")


@dataclass
class ResilientHelpline:
    """After: timeout, bounded retries, retry budget, circuit breaker, fallback model, degraded mode."""

    primary: FaultyModel
    clock: SimClock
    fallback: FaultyModel | None = None
    degrade: bool = True
    timeout: float = 10.0
    policy: RetryPolicy = field(default_factory=lambda: RetryPolicy(max_attempts=2))
    budget: RetryBudget | None = field(default_factory=RetryBudget)
    breaker: CircuitBreaker | None = None
    seed: int = 7
    log: list[dict] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.rng = random.Random(self.seed)
        self.request_id = 0

    def answer(self, question: str) -> Outcome:
        self.request_id += 1
        messages = [user(question)]
        if self.breaker is None or self.breaker.allow():
            try:
                reply = call_with_retry(
                    lambda attempt: self.primary.chat(messages, system=SYSTEM, max_tokens=1000 * attempt, timeout=self.timeout),
                    self.clock, self.policy, self.rng, self.budget, on_attempt=self._logger(self.primary.name),
                )
                if self.breaker:
                    self.breaker.record_success()
                return Outcome(reply.text, "primary")
            except UnusableReply as error:
                if error.problem == "refusal":
                    return Outcome(HANDOFF, "handoff")  # a person should read this one
            except ModelError:
                if self.breaker:
                    self.breaker.record_failure()
        else:
            self._record(self.primary.name, 0, "skipped: breaker open", 0.0)

        if self.fallback:
            started = self.clock.now
            try:
                reply = check_reply(self.fallback.chat(messages, system=SYSTEM, timeout=self.timeout))
                self._record(self.fallback.name, 1, "ok", self.clock.now - started)
                return Outcome(reply.text, "fallback")
            except ModelError as error:
                self._record(self.fallback.name, 1, type(error).__name__, self.clock.now - started)

        if not self.degrade:
            return Outcome("Something went wrong. Please try again.", "error")
        canned = faq_answer(question)
        outcome = Outcome(canned, "faq") if canned else Outcome(HANDOFF, "handoff")
        self._record("none", 0, f"degraded: {outcome.source}", 0.0)
        return outcome

    def _logger(self, model: str):
        return lambda attempt, result, seconds: self._record(model, attempt, result, seconds)

    def _record(self, model: str, attempt: int, result: str, seconds: float) -> None:
        self.log.append({
            "t": round(self.clock.now, 1), "request": self.request_id, "model": model, "attempt": attempt,
            "result": result, "seconds": round(seconds, 1), "breaker": self.breaker.state if self.breaker else "-",
        })
