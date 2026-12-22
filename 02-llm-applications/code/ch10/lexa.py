"""Lexa answers questions about one contract, three ways.

1. NAIVE: answer and cite a clause.
2. GROUNDED: answer only from the contract, or say it is not there.
3. QUOTE_FIRST: copy the supporting quotes first, then answer; code checks
   every quote against the contract, sends failures back once, and abstains if
   the answer still cannot be verified.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

from pydantic import BaseModel, ValidationError

from common import Message, Model, Reply, ScriptedModel, ToolSpec, assistant, get_model, user

from ch10.script import SCRIPT, VERIFIER
from ch10.verify import QuoteCheck, load_contract, split_clauses, unsupported_numbers, verify_quote

DATA = Path(__file__).parent / "data"

NAIVE = "You are Lexa, a legal assistant. Answer the user's question about the contract and cite the clause."

GROUNDED = """You are Lexa, a legal assistant. Answer the question using only the contract in the <contract> tags.
Do not use anything you know about contracts in general or about the law.
Cite the clause number. If the contract does not answer the question, reply with exactly: NOT IN CONTRACT"""

QUOTE_FIRST = """You are Lexa, a legal assistant. Answer the question using only the contract in the <contract> tags.
Do not use anything you know about contracts in general or about the law.

Work in this order:
1. Find the passages that answer the question and copy them word for word, each with its clause number.
2. Write the answer using only what those passages say. Do not put clause numbers in the answer.
3. If no passage answers the question, say so. That is a correct and useful reply.

Reply with JSON only:
{"found": true, "quotes": [{"clause": "5.2", "text": "<exact words from the contract>"}], "answer": "<answer>"}
or
{"found": false, "quotes": [], "answer": ""}"""

VERIFIER_PROMPT = """You check a legal assistant's answer against quotes from a contract.
Decide whether every statement in the answer is supported by the quotes alone.
An answer that says more than the quotes say, or leaves out a condition the quotes contain, is not supported.
Reply with JSON only: {"supported": true or false, "reason": "<one sentence>"}"""

ABSTAIN_MARKERS = ("not in contract", "does not address", "does not say")


@dataclass
class Question:
    id: str
    question: str
    answerable: bool
    must_include: list[str]
    must_not_include: list[str]


def load_questions() -> list[Question]:
    lines = (DATA / "questions.jsonl").read_text(encoding="utf-8").splitlines()
    return [Question(**json.loads(line)) for line in lines if line.strip()]


# --- the scripted model -------------------------------------------------------


def _policy(messages: Sequence[Message], system: str, tools: Sequence[ToolSpec]) -> str:
    first = str(messages[0]["content"])
    question = next(qn for qn in load_questions() if qn.question in first)
    entry = SCRIPT[question.id]
    if system == VERIFIER_PROMPT:
        return json.dumps(VERIFIER.get(question.id, {"supported": True, "reason": "Each statement appears in the quotes."}))
    if '"quotes"' in system:
        attempt = sum(1 for m in messages if m["role"] == "assistant")
        replies = entry["quoted"]
        return replies[min(attempt, len(replies) - 1)]
    if "only the contract" in system:
        return entry.get("grounded", entry["naive"])
    return entry["naive"]


def lexa_model() -> Model:
    return get_model(ScriptedModel(_policy, name="lexa-scripted"))


# --- versions 1 and 2: a plain answer ----------------------------------------


def build_prompt(contract: str, question: str) -> str:
    # Document first, question last.
    return f"<contract>\n{contract}\n</contract>\n\nQuestion: {question}"


@dataclass
class Outcome:
    """What the user is shown for one question."""

    status: str                      # "answered", "not_found" or "needs_review"
    answer: str = ""
    quotes: list[QuoteCheck] = field(default_factory=list)
    note: str = ""
    calls: int = 1
    failures: list[list[str]] = field(default_factory=list)  # problems found on each failed attempt


def ask_plain(model: Model, system: str, contract: str, question: str) -> Outcome:
    reply = model.complete(build_prompt(contract, question), system=system)
    if any(marker in reply.text.lower() for marker in ABSTAIN_MARKERS):
        return Outcome("not_found", note=reply.text)
    return Outcome("answered", answer=reply.text)


# --- version 3: quotes first, verified in code --------------------------------


class Quote(BaseModel):
    clause: str
    text: str


class QuotedAnswer(BaseModel):
    found: bool
    quotes: list[Quote]
    answer: str


def check(parsed: QuotedAnswer, clauses: dict[str, str]) -> tuple[list[QuoteCheck], list[str]]:
    """Return the per-quote results and a list of problems to send back."""
    checks = [verify_quote(qt.clause, qt.text, clauses) for qt in parsed.quotes]
    problems = [f'clause {c.clause}: {c.problem}: "{c.quote}"' for c in checks if not c.ok]
    if not parsed.quotes:
        problems.append("found is true but there are no quotes")
    if not problems:
        for number in unsupported_numbers(parsed.answer, [c.quote for c in checks]):
            problems.append(f"the answer states {number}, which is in none of the quotes")
    return checks, problems


def ask_with_quotes(model: Model, contract: str, question: str, max_attempts: int = 2) -> Outcome:
    clauses = split_clauses(contract)
    messages: list[Message] = [user(build_prompt(contract, question))]
    problems: list[str] = []
    failures: list[list[str]] = []
    for attempt in range(1, max_attempts + 1):
        reply: Reply = model.chat(messages, system=QUOTE_FIRST)
        try:
            parsed = QuotedAnswer.model_validate_json(reply.text)
        except ValidationError as error:
            problems = [f"reply was not the JSON asked for: {error.error_count()} error(s)"]
        else:
            if not parsed.found:
                return Outcome("not_found", note="the model found no passage that answers this", calls=attempt, failures=failures)
            checks, problems = check(parsed, clauses)
            if not problems:
                return Outcome("answered", parsed.answer, checks, calls=attempt, failures=failures)
        failures.append(problems)
        messages += [
            assistant(reply),
            user("Your reply failed verification against the contract:\n- " + "\n- ".join(problems)
                 + '\nCopy quotes exactly from the contract and use only what they say. If the contract does not answer the question, reply with "found": false.'),
        ]
    return Outcome("not_found", note="could not be verified after " + str(max_attempts) + " attempts", calls=max_attempts, failures=failures)


# --- a second pass: does the answer follow from the quotes? -------------------


def verifier_pass(model: Model, question: str, outcome: Outcome) -> Outcome:
    if outcome.status != "answered":
        return outcome
    quotes = "\n".join(f"[{c.clause}] {c.quote}" for c in outcome.quotes)
    prompt = f"Question: {question}\n\n<quotes>\n{quotes}\n</quotes>\n\n<answer>\n{outcome.answer}\n</answer>"
    verdict = json.loads(model.complete(prompt, system=VERIFIER_PROMPT).text)
    outcome.calls += 1
    if not verdict["supported"]:
        outcome.status, outcome.note = "needs_review", verdict["reason"]
    return outcome
