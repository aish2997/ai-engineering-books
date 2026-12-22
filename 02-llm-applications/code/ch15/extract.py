"""Extract a contract's key terms: one call, checked three ways, repaired on failure.

The checks, in the order they run:
1. the reply contains a JSON object;
2. the object fits the ContractTerms schema;
3. every quote is in the clause it names, and the value agrees with its quote.
A failure of any check goes back to the model as text, up to MAX_ATTEMPTS.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import date

from pydantic import ValidationError

from common import Model, assistant, user

from . import prompts
from .accounting import Ledger
from .context import build_context
from .contract import Contract
from .schema import FIELDS, ContractTerms, Duration, Sourced, display
from .verify import numbers, quote_in

MAX_ATTEMPTS = 3
MAX_OUTPUT_TOKENS = 2_000


class ExtractionError(Exception):
    """No attempt produced an object that fits the schema."""


@dataclass
class Extraction:
    terms: ContractTerms
    attempts: int
    unverified: dict[str, str] = field(default_factory=dict)  # field -> why its evidence failed
    problems: list[list[str]] = field(default_factory=list)  # what was wrong after each attempt


def parse_json(text: str) -> dict:
    """Take the outermost {...} so that a code fence or a sentence of preamble does not matter."""
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end < start:
        raise ValueError("no JSON object in the reply")
    return json.loads(text[start : end + 1])


def check_field(name: str, item: Sourced, contract: Contract) -> str | None:
    """Does the evidence exist, and does the value agree with it?"""
    if not item.stated:
        return None
    clause = contract.clause(item.clause or "")
    if clause is None:
        return f"{name}: there is no clause {item.clause!r}"
    if not quote_in(item.quote or "", clause.text):
        return f"{name}: the quote is not word for word in clause {clause.id}"
    found = numbers(item.quote or "")
    if isinstance(item.value, Duration) and (str(item.value.amount) not in found or item.value.unit[:-1] not in item.quote.lower()):
        return f"{name}: the quote does not say {item.value}"
    if isinstance(item.value, date) and not ({str(item.value.day), str(item.value.year)} <= found and f"{item.value:%B}" in item.quote):
        return f"{name}: the quote does not give the date {item.value}"
    return None


def check_evidence(terms: ContractTerms, contract: Contract) -> dict[str, str]:
    checks = {name: check_field(name, getattr(terms, name), contract) for name in FIELDS}
    return {name: problem for name, problem in checks.items() if problem}


def extract_terms(model: Model, contract: Contract, ledger: Ledger | None = None) -> Extraction:
    context = build_context(contract)  # the whole contract, in the cacheable prefix
    prompt = prompts.load("extract", "v1")
    messages = [user(prompt.render())]
    terms: ContractTerms | None = None
    unverified: dict[str, str] = {}
    history: list[list[str]] = []
    for attempt in range(1, MAX_ATTEMPTS + 1):
        reply = model.chat(messages, system=context.system, max_tokens=MAX_OUTPUT_TOKENS)
        if ledger:
            ledger.record(reply, "extract", f"{prompt.id}:{prompt.sha}")
        try:
            if reply.stop_reason != "end_turn":
                raise ValueError(f"the reply stopped early ({reply.stop_reason})")
            terms = ContractTerms.model_validate(parse_json(reply.text))
            unverified = check_evidence(terms, contract)
            problems = list(unverified.values())
        except ValidationError as err:
            problems = [f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in err.errors()]
        except ValueError as err:  # includes json.JSONDecodeError
            problems = [str(err)]
        history.append(problems)
        if not problems:
            break
        messages += [assistant(reply), user(
            "Your reply failed these checks:\n" + "\n".join(f"- {p}" for p in problems)
            + '\nSend the complete corrected JSON object. Copy quotes exactly, without "..." or rewording. '
              'If the contract does not state a term, use "not stated".')]
    if terms is None:
        raise ExtractionError(f"{contract.id}: no valid object after {MAX_ATTEMPTS} attempts: {history[-1]}")
    return Extraction(terms, len(history), unverified, history)


def show(extraction: Extraction) -> None:
    for number, problems in enumerate(extraction.problems, start=1):
        print(f"  attempt {number}: " + ("passed every check" if not problems else "; ".join(problems)))
    for name in FIELDS:
        item = getattr(extraction.terms, name)
        source = f"[{item.clause}] {item.quote[:58]!r}" if item.stated else ""
        flag = "  UNVERIFIED" if name in extraction.unverified else ""
        print(f"  {name:<31}{display(item.value)[:30]:<31}{source}{flag}")


if __name__ == "__main__":
    from .contract import load_all
    from .scripted import scripted

    for contract in load_all().values():
        print(f"{contract.id} (large model)")
        show(extract_terms(scripted("large"), contract))
        print()
