"""The 60-turn Helpline chat, a scripted model that can only answer from what
it is sent, and the loop that replays the chat through a history strategy."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol, Sequence

from common import Message, Model, ScriptedModel, assistant, call, estimate_tokens, get_model, tool_result, user

DATA = Path(__file__).parent / "data" / "helpline_chat.jsonl"

SYSTEM = """You are Helpline, the support assistant for an online electronics shop.
Answer only from the policy below. If the policy does not cover a question, say so.

Policy:
- Returns within 30 days of delivery. Opened items have a 15% restocking fee; unopened items are refunded in full.
- Refunds arrive within 5 business days. Refunds over $200 need a human agent's approval.
- Standard shipping: 3-5 business days, $4.99, free on orders over $50. Express: 1-2 business days, $14.99. US and Canada only.
- Warranty: 12 months against defects. Accidental damage is not covered.
- Orders can be cancelled or re-addressed only while "processing". Customers see order status under Account > Orders. Prices are in US dollars."""

TOOLS = [{
    "name": "lookup_order",
    "description": "Look up one order by its order number.",
    "input_schema": {"type": "object", "properties": {"order_id": {"type": "string"}}, "required": ["order_id"]},
}]

ORDER_RE = re.compile(r"\bA-\d{4}\b")
LABEL_RE = re.compile(r"\bRL-\d{5}\b")


@dataclass
class Turn:
    turn: int
    user: str
    reply: str = ""
    tool: dict | None = None
    probe: str = ""   # "order_number" or "label_code": the model must find the answer itself
    expect: str = ""


def load_chat(path: Path = DATA) -> list[Turn]:
    return [Turn(**json.loads(line)) for line in path.read_text().splitlines() if line.strip()]


@dataclass
class Request:
    """What one model call is sent. `system` is a list of blocks, most stable first."""

    system: list[str]
    messages: list[Message]

    @property
    def system_text(self) -> str:
        return "\n\n".join(self.system)


def message_text(message: Message) -> str:
    parts = [str(message.get("content", ""))]
    for tc in message.get("tool_calls", []):
        parts.append(f"{tc.name} {json.dumps(tc.args, sort_keys=True)}")
    return "\n".join(parts)


def message_tokens(message: Message) -> int:
    return estimate_tokens(message_text(message))


# --- the scripted model -----------------------------------------------------


def helpline_model(turns: Sequence[Turn]) -> Model:
    """A stand-in for the chat model.

    Ordinary turns get the reply written in the data file. On a probe turn the
    model searches everything it was sent, system prompt first, and answers
    with the first order number (or label code) it can see. If there is none,
    it says so. It cannot know anything that was trimmed away.
    """
    by_user = {t.user: t for t in turns}

    def policy(messages: Sequence[Message], system: str, tools: Sequence[dict]) -> str | object:
        last_user = next(m for m in reversed(messages) if m["role"] == "user")
        turn = by_user[last_user["content"]]
        if messages[-1]["role"] == "tool":
            return turn.reply
        sent = system + "\n" + "\n".join(message_text(m) for m in messages)
        if turn.probe == "order_number":
            found = ORDER_RE.findall(sent)
            if found:
                return f"Your order number is {found[0]}."
            return "I'm sorry, I can't see an order number in our conversation. Could you give it to me again? It's under Account > Orders."
        if turn.probe == "label_code":
            found = LABEL_RE.findall(sent)
            if found:
                return f"The label code you gave me is {found[0]}."
            return "I'm sorry, I can't see a label code in our conversation. It is printed on the returns label."
        if turn.tool:
            return call(turn.tool["name"], **turn.tool["args"])
        return turn.reply

    return get_model(ScriptedModel(policy, name="helpline-scripted"))


# --- request validation, the way a provider's API does it ---------------------


class InvalidRequest(Exception):
    """The API would reject this request with HTTP 400."""


class ContextTooLong(InvalidRequest):
    pass


def validate_request(messages: Sequence[Message]) -> None:
    """Every tool result must follow its tool call, and every call needs a result."""
    open_calls: set[str] = set()
    for i, m in enumerate(messages):
        if m["role"] == "tool":
            if m["tool_call_id"] not in open_calls:
                raise InvalidRequest(f"messages[{i}]: tool result {m['tool_call_id']} has no matching tool call before it")
            open_calls.discard(m["tool_call_id"])
        else:
            if open_calls:
                raise InvalidRequest(f"messages[{i}]: tool call {sorted(open_calls)[0]} was not followed by its result")
            open_calls = {tc.id for tc in m.get("tool_calls", [])}
    if open_calls:
        raise InvalidRequest(f"tool call {sorted(open_calls)[0]} was not followed by its result")


# --- replaying the chat -------------------------------------------------------


class Strategy(Protocol):
    name: str

    def build(self, system: str, history: Sequence[Message]) -> Request: ...


@dataclass
class TurnLog:
    turn: int
    input_tokens: int = 0     # summed over the model calls of this turn (a tool turn has two)
    output_tokens: int = 0
    reply: str = ""
    probe: str = ""
    passed: bool | None = None  # None on turns that are not probes
    requests: list[Request] = field(default_factory=list)


@dataclass
class Run:
    name: str
    logs: list[TurnLog] = field(default_factory=list)
    history: list[Message] = field(default_factory=list)
    error: str = ""

    @property
    def input_tokens(self) -> int:
        return sum(log.input_tokens for log in self.logs)

    @property
    def output_tokens(self) -> int:
        return sum(log.output_tokens for log in self.logs)

    def probe(self, turn: int) -> str:
        log = next((l for l in self.logs if l.turn == turn), None)
        if log is None:
            return "-"
        return "pass" if log.passed else "FAIL"


def run_tool(turns: Sequence[Turn], order_id: str) -> dict:
    orders = {t.tool["args"]["order_id"]: t.tool["result"] for t in turns if t.tool}
    return orders.get(order_id, {"error": f"no order {order_id}"})


def run_chat(
    strategy: Strategy,
    turns: Sequence[Turn] | None = None,
    model: Model | None = None,
    history: list[Message] | None = None,
    context_limit: int | None = None,
) -> Run:
    """Replay the scripted customer through `strategy`.

    `history` is the stored conversation. It is only ever appended to; the
    strategy decides which part of it each request carries.
    """
    turns = list(turns if turns is not None else load_chat())
    model = model or helpline_model(load_chat())
    run = Run(name=strategy.name, history=history if history is not None else [])
    for turn in turns:
        log = TurnLog(turn=turn.turn, probe=turn.probe)
        run.history.append(user(turn.user))
        try:
            while True:
                request = strategy.build(SYSTEM, run.history)
                validate_request(request.messages)
                reply = model.chat(request.messages, system=request.system_text, tools=TOOLS)
                if context_limit and reply.input_tokens > context_limit:
                    raise ContextTooLong(f"prompt is {reply.input_tokens:,} tokens, the context window is {context_limit:,}")
                log.requests.append(request)
                log.input_tokens += reply.input_tokens
                log.output_tokens += reply.output_tokens
                run.history.append(assistant(reply))
                if not reply.tool_calls:
                    break
                for tc in reply.tool_calls:
                    run.history.append(tool_result(tc, json.dumps(run_tool(turns, tc.args["order_id"]))))
        except InvalidRequest as exc:
            run.error = f"turn {turn.turn}: {type(exc).__name__}: {exc}"
            break
        log.reply = reply.text
        if turn.probe:
            log.passed = turn.expect in reply.text
        run.logs.append(log)
    return run
