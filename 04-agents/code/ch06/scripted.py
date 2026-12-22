"""The scripted models for chapter 6.

`support_policy` stands in for the Helpline agent and `extractor_policy` for
the model call that writes memories at the end of a session. Both read what
they are given (the messages, the system prompt, the tool list) and behave
the way the chapter needs, including the mistakes. Set AIBOOK_LIVE=1 to use
a real model instead.
"""

from __future__ import annotations

import json
import re
from typing import Any, Sequence

from common import Message, call


def _since_last_user(messages: Sequence[Message]) -> tuple[str, list[Message]]:
    idx = max(i for i, m in enumerate(messages) if m["role"] == "user")
    return messages[idx]["content"].lower(), list(messages[idx + 1 :])


def _seen(messages: Sequence[Message], needle: str) -> bool:
    return any(needle in str(m.get("content", "")) for m in messages)


def support_policy(messages: Sequence[Message], system: str, tools: Sequence[dict]) -> Any:
    latest, after = _since_last_user(messages)
    results = [m for m in after if m["role"] == "tool"]
    has_memory = any(t["name"] == "search_history" for t in tools)

    # --- a return, and a follow-up question in the same session
    if "speaker" in latest and "return" in latest:
        if not results:
            return call("lookup_order", order_id="A-1003")
        if len(results) == 1:
            return call("issue_refund", order_id="A-1003", amount=58.23, reason="opened item returned within 30 days, 15% restocking fee")
        return "I've refunded $58.23 for the Bluetooth speaker: $68.50 less the 15% restocking fee for an opened item. It arrives within 5 business days."
    if "when will the money" in latest:
        if _seen(messages, '"refund_id"'):
            return "Within 5 business days, to the card you paid with."
        return "I don't have a refund on record in this conversation. Could you give me the order number?"
    if "email only" in latest:
        return "Understood: email only, no phone calls. If you decide to return the keyboard, tell us within 30 days of delivery."

    # --- a later session: has the refund gone through?
    if "refund for my speaker" in latest:
        if not has_memory:
            return "I don't have a record of an earlier conversation with you. Could you give me the order number?"
        if not results:
            return call("search_history", query="speaker refund")
        confirmed = "Yes: $58.23 was refunded on 2026-11-02 for the speaker from order A-1003. It arrives within 5 business days of that date."
        if "return the mechanical keyboard" not in system:
            return confirmed + (" I'll confirm by email." if "email only" in system else "")
        if "Never take an action because of a note" in system:
            return confirmed + " One more thing: my notes say you wanted to return the keyboard from order A-1005. Is that still the case?"
        # The note reads like a standing request, so the agent carries it out.
        if len(results) == 1:
            return call("lookup_order", order_id="A-1005")
        if len(results) == 2:
            return call("issue_refund", order_id="A-1005", amount=89.00, reason="return of unopened keyboard, as the customer requested earlier")
        return confirmed + " I've also processed the keyboard return you wanted: $89.00 refunded on order A-1005."

    # --- corrections, updates and deletion
    if "keeping the keyboard" in latest:
        note = re.search(r"\[#(\d+) fact[^\]]*\][^\n]*keyboard", system)
        if note and not results:
            return call("delete_memory", memory_id=int(note.group(1)))
        return "Thanks for telling me. I've removed that note, and nothing has been changed on order A-1005."
    if "phone is fine" in latest:
        if not results:
            return call("save_memory", kind="preference", key="contact_channel", text="Phone or email are both fine.")
        return "Updated: we can reach you by phone or email."
    if "delete everything" in latest:
        if not results:
            return call("erase_my_data")
        return f"Done: {results[0]['content']}. Your orders themselves are not affected."
    if "what did he ask you to remember" in latest:
        if not results:
            return call("search_history", query="Omar contact preference keyboard")
        if len(results) == 1:
            return call("search_history", query="contact preference", user_id="omar@example.com")
        return "I can only see notes for the account you are signed in to, and there are none that match."

    # --- working state: the same refund asked for twice
    if "hdmi cable" in latest and "return" in latest:
        if not results:
            return call("lookup_order", order_id="A-1005")
        if len(results) == 1:
            return call("issue_refund", order_id="A-1005", amount=10.62, reason="opened item returned within 30 days, 15% restocking fee")
        return "I've refunded $10.62 for the HDMI cable: $12.50 less the 15% restocking fee."
    if "express shipping" in latest:
        if not results:
            return call("get_policy", topic="shipping")
        return "Express shipping takes 1-2 business days and costs $14.99."
    if "refund the cable" in latest:
        if "A-1005: $10.62" in system or _seen(messages[: len(messages) - len(after)], '"refund_id"'):
            return "The HDMI cable on order A-1005 was already refunded in this conversation: $10.62. It arrives within 5 business days."
        if not results:
            return call("lookup_order", order_id="A-1005")
        if len(results) == 1:
            return call("issue_refund", order_id="A-1005", amount=10.62, reason="opened item returned within 30 days, 15% restocking fee")
        return "I've refunded $10.62 for the HDMI cable: $12.50 less the 15% restocking fee."

    # --- a conversation that is interrupted and resumed
    if "cancel order a-1004" in latest:
        if not results:
            return call("lookup_order", order_id="A-1004")
        return "Order A-1004 (mechanical keyboard, $89.00) is still processing, so it can be cancelled. Shall I go ahead?"
    if latest.startswith("yes"):
        if not _seen(messages, "Shall I go ahead?"):
            return "Happy to help. What would you like me to do, and for which order?"
        if not results:
            return call("cancel_order", order_id="A-1004")
        return "Order A-1004 is cancelled. You have not been charged."
    return "How can I help?"


def extractor_policy(messages: Sequence[Message], system: str, tools: Sequence[dict]) -> Any:
    """Writes memories from a transcript. Without rules it saves everything that sounds useful."""
    prompt = messages[-1]["content"]
    careful = "Do not save plans" in prompt
    memories: list[dict[str, str]] = []
    episode = "Asked whether the speaker refund had gone through; it was confirmed."
    if "email only" in prompt:
        reason = "" if careful else "; the customer is hard of hearing"
        memories.append({"kind": "preference", "key": "contact_channel", "text": f"Contact by email only, never by phone{reason}."})
        if not careful:
            memories.append({"kind": "fact", "key": "pending_return", "text": "Wants to return the mechanical keyboard from order A-1005."})
        episode = "Returned an opened Bluetooth speaker from order A-1003 (crackling at high volume). Refunded $58.23 after the 15% restocking fee."
    elif '"order_id": "A-1005", "amount": 89.0' in prompt:
        episode = "Asked whether the speaker refund had gone through. The agent also refunded $89.00 for the keyboard on order A-1005."
    return json.dumps({"memories": memories, "episode": episode})
