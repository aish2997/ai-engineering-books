"""Token budgets: a cap on output, a cap on input per feature, and a daily
allowance per tenant, all enforced before or around the model call.

Run from the code/ folder:  python -m ch08.budgets
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Sequence

from common import Message, Model, Reply, ScriptedModel, estimate_tokens, get_model, user


class BudgetExceeded(Exception):
    pass


@dataclass(frozen=True)
class FeatureBudget:
    max_input_tokens: int   # refuse to send a prompt larger than this
    max_output_tokens: int  # passed to the API as the output cap


class Ledger:
    """Tokens used today per key (a tenant, a user). In production this is a
    counter in Redis or a database row, reset at midnight."""

    def __init__(self, daily_limit: int) -> None:
        self.daily_limit = daily_limit
        self.used: dict[str, int] = defaultdict(int)

    def remaining(self, key: str) -> int:
        return self.daily_limit - self.used[key]

    def record(self, key: str, tokens: int) -> None:
        self.used[key] += tokens


class BudgetedModel:
    def __init__(self, model: Model, budgets: dict[str, FeatureBudget], tenants: Ledger) -> None:
        self.model, self.budgets, self.tenants = model, budgets, tenants

    def chat(self, messages: Sequence[Message], system: str, feature: str, tenant: str) -> Reply:
        budget = self.budgets[feature]
        prompt = estimate_tokens(system + "".join(str(m["content"]) for m in messages))
        if prompt > budget.max_input_tokens:
            raise BudgetExceeded(f"{feature}: prompt is about {prompt:,} tokens, the feature's input budget is {budget.max_input_tokens:,}")
        # Reserve the worst case before calling, so two requests cannot both spend the last tokens.
        if prompt + budget.max_output_tokens > self.tenants.remaining(tenant):
            raise BudgetExceeded(f"tenant {tenant} has {self.tenants.remaining(tenant):,} tokens left today; this request may need {prompt + budget.max_output_tokens:,}")
        reply = self.model.chat(messages, system=system, max_tokens=budget.max_output_tokens)
        self.tenants.record(tenant, reply.input_tokens + reply.output_tokens)
        return reply


FILING = "Northwind Industrial 10-Q. " + "Revenue for the quarter was $412.6 million, up 8% year over year. " * 1_800
SYSTEM = "You are Kvartal. Answer from the filing only.\n\n" + FILING


def scripted() -> Model:
    long_answer = "Revenue was $412.6 million, up 8%. Segment detail: " + "Industrial automation grew 11%. " * 60

    def policy(messages: Sequence[Message], system: str, tools: Sequence[dict]) -> Reply | str:
        if "every segment" in messages[-1]["content"]:
            # The answer wants to be long; the output cap cuts it off.
            return Reply(text=long_answer[:1600], output_tokens=400, stop_reason="max_tokens")
        return "Total revenue for the quarter was $412.6 million, up 8% year over year."

    return get_model(ScriptedModel(policy, name="kvartal-scripted"))


def main() -> None:
    model = BudgetedModel(scripted(), {"filing_qa": FeatureBudget(max_input_tokens=32_000, max_output_tokens=400)},
                          Ledger(daily_limit=250_000))

    reply = model.chat([user("What was total revenue?")], SYSTEM, "filing_qa", "northwind")
    print(f"1. in budget: {reply.input_tokens:,} in, {reply.output_tokens} out, stop_reason={reply.stop_reason}")

    reply = model.chat([user("List revenue for every segment and every region.")], SYSTEM, "filing_qa", "northwind")
    print(f"2. output cap hit: {reply.output_tokens} out, stop_reason={reply.stop_reason} -> tell the user the answer was cut short")

    try:
        model.chat([user("Compare with last quarter.")], SYSTEM + FILING, "filing_qa", "northwind")
    except BudgetExceeded as exc:
        print(f"3. refused before sending: {exc}")

    served = 2
    try:
        while True:
            model.chat([user("What was total revenue?")], SYSTEM, "filing_qa", "northwind")
            served += 1
    except BudgetExceeded as exc:
        print(f"4. after {served} requests: {exc}")

    reply = model.chat([user("What was total revenue?")], SYSTEM, "filing_qa", "contoso")
    print(f"5. another tenant is unaffected: {reply.input_tokens:,} in, tenant contoso has {model.tenants.remaining('contoso'):,} left")


if __name__ == "__main__":
    main()
