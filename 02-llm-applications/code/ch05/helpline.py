"""The Helpline assistant for this chapter: system prompt, scripted model, trace printer.

Offline, the "model" is `helpline_policy`, a function that reads the
conversation and decides what a support model would plausibly do next: ask for
a tool, or answer from the tool results. It only ever sees what a real model
would see (the messages, the system prompt and the tool definitions).
"""

from __future__ import annotations

import json
import re
from datetime import date
from typing import Sequence

from common import Message, ScriptedModel, ToolCall, ToolSpec, call, get_model
from common.llm import Model, Response

SYSTEM = """You are Helpline, the support assistant for an online electronics shop.
Use the tools to get order data. Never state an order's status from memory.
Shop policy: standard shipping takes 3-5 business days and costs $4.99 (free on orders over $50). Express takes 1-2 business days and costs $14.99. We ship to the US and Canada only. Orders can be cancelled only while their status is "processing". Refunds arrive within 5 business days."""

ORDER_ID = re.compile(r"\bA-\d{4}\b")


def _day(iso: str) -> str:
    d = date.fromisoformat(iso)
    return f"{d.day} {d.strftime('%B %Y')}"


def _status_sentence(o: dict) -> str:
    head = f"Order {o['order_id']} ({o['item']}, ${o['total_usd']:.2f})"
    if o["status"] == "delivered":
        return f"{head} was delivered on {_day(o['delivered_on'])}."
    if o["status"] == "shipped":
        first, last = o["estimated_delivery"].split(" to ")
        return (
            f"{head} shipped on {_day(o['shipped_on'])} by {o['shipping']} shipping "
            f"and should arrive between {_day(first)} and {_day(last)}."
        )
    return f"{head} is still {o['status']} and has not shipped yet."


def _this_turn(messages: Sequence[Message]) -> tuple[str, dict[tuple[str, str], Message]]:
    """The latest user message, and the tool results that came after it.

    Results are keyed by (tool name, order id the model asked for).
    """
    start = max(i for i, m in enumerate(messages) if m["role"] == "user")
    asked: dict[str, ToolCall] = {}
    results: dict[tuple[str, str], Message] = {}
    for m in messages[start + 1 :]:
        for tc in m.get("tool_calls", []):
            asked[tc.id] = tc
        if m["role"] == "tool":
            tc = asked[m["tool_call_id"]]
            results[(tc.name, str(tc.args.get("order_id")))] = m
    return messages[start]["content"], results


def helpline_policy(sloppy: bool = False):
    """Build the scripted behaviour. `sloppy=True` adds one deliberate flaw:
    the first lookup drops the "A-" prefix from the order id."""

    def policy(messages: Sequence[Message], system: str, tools: Sequence[ToolSpec]) -> Response:
        offered = {t["name"] for t in tools}
        question, results = _this_turn(messages)
        ids = list(dict.fromkeys(ORDER_ID.findall(question)))

        if "lookup_order" not in offered:
            if ids:
                return "I can't look up orders at the moment. You can see your order's status under Account > Orders."
            return _policy_answer(question)

        if not ids:
            if "you must call a tool" in system.lower():
                # Forced to call something with nothing to look up, the model fills the argument in.
                return call("lookup_order", order_id="A-0000")
            return _policy_answer(question)

        pending = [i for i in ids if ("lookup_order", i) not in results]
        if pending:
            if sloppy and not results:
                return call("lookup_order", order_id=pending[0].removeprefix("A-"))
            calls = [call("lookup_order", order_id=i) for i in pending]
            return calls[0] if len(calls) == 1 else calls

        wants_cancel = "cancel" in question.lower() and "cancel_order" in offered
        sentences: list[str] = []
        for i in ids:
            found = results[("lookup_order", i)]
            if found.get("is_error"):
                sentences.append(
                    f"I couldn't find an order {i} on your account. "
                    "Please check the number under Account > Orders."
                )
                continue
            order = json.loads(found["content"])
            if not wants_cancel:
                sentences.append(_status_sentence(order))
            elif order["status"] != "processing":
                sentences.append(
                    f"Order {i} ({order['item']}) has already {order['status']}, so it can no longer "
                    "be cancelled. You can return it within 30 days of delivery."
                )
            elif ("cancel_order", i) not in results:
                return call("cancel_order", order_id=i)
            elif results[("cancel_order", i)].get("is_error"):
                sentences.append(f"I couldn't cancel order {i}: {results[('cancel_order', i)]['content']}")
            else:
                done = json.loads(results[("cancel_order", i)]["content"])
                sentences.append(
                    f"I've cancelled order {i} ({order['item']}). Your refund of "
                    f"${done['refund_usd']:.2f} will arrive within 5 business days."
                )
        return " ".join(sentences)

    return policy


def _policy_answer(question: str) -> str:
    q = question.lower()
    if "ship" in q or "canada" in q or "deliver" in q:
        return (
            "Yes, we ship to Canada. Standard shipping takes 3-5 business days and costs $4.99 "
            "(free on orders over $50); express takes 1-2 business days and costs $14.99."
        )
    return "Could you give me your order number? It looks like A-1234."


def helpline_model(sloppy: bool = False) -> Model:
    return get_model(ScriptedModel(helpline_policy(sloppy), name="helpline-scripted"))


def show(message: Message) -> None:
    """Print one message of the conversation on one or two lines."""
    role = message["role"]
    if role == "tool":
        flag = "  (is_error)" if message.get("is_error") else ""
        print(f"tool result  [{message['tool_call_id']}]{flag} {message['content']}")
        return
    if message.get("content"):
        print(f"{role:<12} {message['content']}")
    for tc in message.get("tool_calls", []):
        print(f"{role:<12} tool call [{tc.id}] {tc.name}({json.dumps(tc.args)})")
