"""The shape of the extracted contract terms.

Every field carries the value, the sentence it came from and the clause
number. A term the contract does not state is the string "not stated" with
no quote, so the model has an honest way to say nothing.
"""

from __future__ import annotations

from datetime import date
from typing import Generic, Literal, TypeVar

from pydantic import BaseModel, ConfigDict, Field, model_validator

NOT_STATED = "not stated"
T = TypeVar("T")


class Duration(BaseModel):
    model_config = ConfigDict(extra="forbid")
    amount: int = Field(gt=0)
    unit: Literal["hours", "days", "months", "years"]

    def __str__(self) -> str:
        return f"{self.amount} {self.unit}"


class Sourced(BaseModel, Generic[T]):
    """A value plus the evidence for it."""

    model_config = ConfigDict(extra="forbid")
    value: T | Literal["not stated"]
    quote: str | None = None
    clause: str | None = None

    @property
    def stated(self) -> bool:
        return self.value != NOT_STATED

    @model_validator(mode="after")
    def evidence_matches_value(self) -> "Sourced[T]":
        if self.stated and not (self.quote and self.clause):
            raise ValueError("a stated value needs a quote and a clause")
        if not self.stated and (self.quote or self.clause):
            raise ValueError('"not stated" must have quote and clause set to null')
        return self


class ContractTerms(BaseModel):
    model_config = ConfigDict(extra="forbid")
    effective_date: Sourced[date]
    governing_law: Sourced[str]
    initial_term: Sourced[Duration]
    auto_renewal: Sourced[bool]
    renewal_notice: Sourced[Duration]
    payment_terms: Sourced[Duration]
    convenience_termination_notice: Sourced[Duration]
    liability_cap: Sourced[str]
    breach_notification: Sourced[Duration]


FIELDS = list(ContractTerms.model_fields)


def display(value: object) -> str:
    """One comparable, printable form per value: '36 months', '2025-03-01', 'True'."""
    return value.isoformat() if isinstance(value, date) else str(value)
