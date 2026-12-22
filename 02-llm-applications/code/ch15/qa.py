"""Answer a question about a contract: quotes first, verified in code, or no answer.

One attempt is at most two model calls: the first reply and, if it fails
verification, one repair. If the model says the selected clauses do not hold
the answer, the question is asked once more with the whole contract.
"""

from __future__ import annotations

import re
from typing import Iterator, Literal

from pydantic import BaseModel

from common import Model, Reply, assistant, user

from . import prompts
from .accounting import Ledger
from .context import Context, build_context
from .contract import Contract
from .simulated import ModelError
from .verify import markers, numbers, quote_in, strip_markers

MAX_OUTPUT_TOKENS = 600
NOT_IN_CONTRACT = "NOT_IN_CONTRACT"
_QUOTE_LINE = re.compile(r'^\[([^\]]+)\]\s*"(.+)"\s*$', re.M)
ABSTAIN_TEXT = {
    "not_in_contract": "The contract text does not answer this question.",
    "unverified": "I could not produce an answer whose quotes and figures check against the contract.",
    "refused": "The model declined to answer this question.",
}


class Citation(BaseModel):
    clause: str
    quote: str


class Answer(BaseModel):
    status: Literal["answered", "abstained"]
    text: str
    citations: list[Citation] = []
    reason: str | None = None  # why it abstained
    problems: list[str] = []  # what verification found, when it failed
    context: str = "full"  # the context mode that produced this result
    widened: bool = False  # the selected clauses were not enough
    model: str = ""
    calls: int = 0
    degraded: bool = False  # served by the fallback model
    seconds: float = 0.0


def parse_reply(text: str) -> tuple[list[Citation], str]:
    quotes = re.search(r"<quotes>(.*?)</quotes>", text, re.S)
    answer = re.search(r"<answer>(.*?)</answer>", text, re.S)
    if not quotes or not answer:
        raise ValueError("the reply is not in the <quotes>/<answer> format")
    return [Citation(clause=c, quote=q) for c, q in _QUOTE_LINE.findall(quotes.group(1))], answer.group(1).strip()


def check_quotes(citations: list[Citation], context: Context) -> list[str]:
    """Every quote must be word for word in a clause the model was given."""
    by_id = {c.id: c for c in context.clauses}
    problems = [] if citations else ["there are no quotes"]
    for cite in citations:
        if cite.clause not in by_id:
            problems.append(f"[{cite.clause}] is not a clause you were given")
        elif not quote_in(cite.quote, by_id[cite.clause].text):
            problems.append(f"the quote for [{cite.clause}] is not word for word in that clause")
    return problems


def check_answer(answer: str, citations: list[Citation]) -> list[str]:
    """The answer may cite only quoted clauses, and may state only figures the quotes contain."""
    quoted = {c.clause for c in citations}
    cited = markers(answer)
    problems = [] if cited else ["the answer cites no clause"]
    problems += [f"the answer cites [{m}], which is not quoted" for m in cited if m not in quoted]
    unsupported = numbers(strip_markers(answer)) - numbers(" ".join(c.quote for c in citations))
    problems += [f"the figure {n} is in the answer but in none of the quotes" for n in sorted(unsupported)]
    return problems


def _abstain(reason: str, **extra: object) -> Answer:
    return Answer(status="abstained", text=ABSTAIN_TEXT[reason], reason=reason, **extra)


def _judge(reply: Reply, context: Context) -> Answer:
    """Turn one model reply into an answer, or an abstention with the problems found."""
    if reply.stop_reason == "refusal":
        return _abstain("refused")
    try:
        if reply.stop_reason == "max_tokens":
            raise ValueError("the reply was cut off at the output limit")
        citations, text = parse_reply(reply.text)
    except ValueError as err:
        return _abstain("unverified", problems=[str(err)])
    if text == NOT_IN_CONTRACT:
        return _abstain("not_in_contract")
    problems = check_quotes(citations, context) + check_answer(text, citations)
    if problems:
        return _abstain("unverified", problems=problems)
    return Answer(status="answered", text=text, citations=citations)


def _attempt(model: Model, context: Context, question: str, version: str, ledger: Ledger | None) -> Answer:
    prompt = prompts.load("qa", version)
    messages = [user(prompt.render(selected=context.selected, question=question))]
    for call in (1, 2):
        reply = model.chat(messages, system=context.system, max_tokens=MAX_OUTPUT_TOKENS)
        if ledger:
            ledger.record(reply, "qa", f"{prompt.id}:{prompt.sha}")
        result = _judge(reply, context)
        result.model, result.calls, result.context = reply.model, call, context.mode
        if not result.problems:
            return result
        messages += [assistant(reply), user(
            "Your reply failed these checks:\n" + "\n".join(f"- {p}" for p in result.problems)
            + "\nReply again in the same format. Copy quotes exactly, and state only figures that appear in them.")]
    return result


def ask(model: Model, contract: Contract, question: str, *, version: str = "v2", mode: str = "auto",
        widen: bool = True, follow_references: bool = True, ledger: Ledger | None = None) -> Answer:
    context = build_context(contract, question, mode, follow_references)
    result = _attempt(model, context, question, version, ledger)
    if widen and context.mode == "selected" and result.reason == "not_in_contract":
        # "Not in the clauses I was shown" is not "not in the contract": look at all of it.
        calls = result.calls
        result = _attempt(model, build_context(contract, question, "full"), question, version, ledger)
        result.calls, result.widened = result.calls + calls, True
    return result


def ask_stream(model: Model, contract: Contract, question: str, *, version: str = "v2", mode: str = "auto",
               ledger: Ledger | None = None) -> Iterator[tuple[str, dict]]:
    """Yield (event, data) pairs: status, citation, token, then done, or error.

    The quotes arrive first and are held back until every one has been checked,
    so no answer text reaches the user ahead of its evidence. If anything
    fails, the request falls back to the non-streaming path.
    """
    context = build_context(contract, question, mode)
    prompt = prompts.load("qa", version)
    messages = [user(prompt.render(selected=context.selected, question=question))]
    yield "status", {"stage": "reading", "context": context.mode, "clauses": len(context.clauses)}
    buffer, sent, citations, open_tag, close_tag = "", 0, None, "<answer>\n", "</answer>"
    try:
        for chunk in model.stream(messages, system=context.system, max_tokens=MAX_OUTPUT_TOKENS):
            buffer += chunk
            if citations is None and open_tag in buffer:
                citations, _ = parse_reply(buffer + close_tag)
                if NOT_IN_CONTRACT in buffer or check_quotes(citations, context):
                    break  # nothing has been shown yet, so the slow path can take over
                for cite in citations:
                    yield "citation", cite.model_dump()
            if citations is not None:
                # Hold back a tail that could be the start of the closing tag.
                body = buffer.split(open_tag, 1)[1].split(close_tag)[0].rstrip("\n")
                held = next((n for n in range(len(close_tag) - 1, 0, -1) if body.endswith(close_tag[:n])), 0)
                ready = body if close_tag in buffer else body[: len(body) - held]
                if ready[sent:]:
                    yield "token", {"text": ready[sent:]}
                    sent = len(ready)
    except ModelError as err:
        # Text already shown cannot be unsent. Say plainly that the answer is incomplete.
        yield "error", {"message": "The answer was interrupted. Please ask again.", "cause": type(err).__name__}
        return
    reply = getattr(model, "last_reply", None)
    if reply is not None and sent:
        if ledger:
            ledger.record(reply, "qa", f"{prompt.id}:{prompt.sha}")
        result = _judge(reply, context)
        result.model, result.calls, result.context = reply.model, 1, context.mode
    else:
        yield "status", {"stage": "checking again"}
        result = ask(model, contract, question, version=version, mode=mode, ledger=ledger)
    if sent and result.status != "answered":
        yield "retract", {"problems": result.problems}  # the client removes the text it displayed
    yield "done", result.model_dump()


if __name__ == "__main__":
    from .contract import load_contract
    from .scripted import scripted

    msa = load_contract("msa-harbourline")
    for question in ["Can the Customer terminate for convenience, and what does it cost?",
                     "Can the price go up?",
                     "What audit rights does the Customer have?",
                     "How much does the Customer pay each quarter?"]:
        a = ask(scripted("large"), msa, question, mode="selected")
        print(f"Q: {question}")
        print(f"   {a.status} after {a.calls} call(s), context: {a.context}" + (", widened" if a.widened else ""))
        print(f"   {a.text}")
        for cite in a.citations:
            print(f"     [{cite.clause}] {cite.quote[:70]!r}")
        for problem in a.problems:
            print(f"     problem: {problem}")
        print()
