"""The feature, wired together: contracts, models, the reliability layer and the ledger."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterator

from common import Model, get_model

from . import qa
from .accounting import Ledger
from .contract import Contract, load_all
from .extract import Extraction, extract_terms
from .reliability import ReliableModel, RetryPolicy
from .scripted import scripted
from .simulated import LARGE, SMALL, SimClock, SimModel

# The model choice, in one place. The reasons are in ch15/model_choice.py.
PRIMARY, FALLBACK = LARGE, SMALL


@dataclass
class Lexa:
    model: Model
    clock: SimClock
    contracts: dict[str, Contract] = field(default_factory=load_all)
    ledger: Ledger = field(default_factory=Ledger)
    qa_version: str = "v2"
    mode: str = "auto"

    def extract(self, contract_id: str) -> Extraction:
        return extract_terms(self.model, self.contracts[contract_id], self.ledger)

    def ask(self, contract_id: str, question: str) -> qa.Answer:
        started = self.clock.now()
        answer = qa.ask(self.model, self.contracts[contract_id], question,
                        version=self.qa_version, mode=self.mode, ledger=self.ledger)
        return self._finish(answer, started)

    def ask_stream(self, contract_id: str, question: str) -> Iterator[tuple[str, dict]]:
        started = self.clock.now()
        for event, data in qa.ask_stream(self.model, self.contracts[contract_id], question,
                                         version=self.qa_version, mode=self.mode, ledger=self.ledger):
            if event == "done":
                data = self._finish(qa.Answer(**data), started).model_dump()
            yield event, data

    def _finish(self, answer: qa.Answer, started: float) -> qa.Answer:
        answer.seconds = round(self.clock.now() - started, 2)
        # The fallback is the tier that the test set says is weaker. Say so.
        answer.degraded = answer.model == FALLBACK.name
        return answer


def build(policy: RetryPolicy = RetryPolicy(), **settings: str) -> tuple[Lexa, SimModel, SimModel]:
    """A Lexa on scripted models, plus the two models so a test can inject faults.

    With AIBOOK_LIVE=1 the primary is a real model and the simulated faults,
    clock and cache do not apply to it.
    """
    clock = SimClock()
    primary = SimModel(scripted("large"), PRIMARY, clock)
    fallback = SimModel(scripted("small"), FALLBACK, clock)
    model = ReliableModel(get_model(primary), fallback, clock, policy)
    return Lexa(model, clock, **settings), primary, fallback
