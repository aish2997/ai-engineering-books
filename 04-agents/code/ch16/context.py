"""Keeping the model's view of a run small.

The full message list is the record and is never edited. What the model is
sent each turn is a view of it, in which tool results older than the last
few are replaced by a one-line stub.
"""

from __future__ import annotations

from typing import Sequence

from common.llm import Message, estimate_tokens

NEVER_CLEARED = {"refund_items"}  # what money moved stays visible for the whole run
SUPERSEDED = {"update_plan"}  # only the newest result of these matters
MAX_RESULT_CHARS = 1500


def clip(result: str, limit: int = MAX_RESULT_CHARS) -> str:
    """Cap one tool result on the way in, so no single call can flood the window."""
    if len(result) <= limit:
        return result
    return result[:limit] + f"\n[truncated: {len(result) - limit} more characters. Ask for something narrower.]"


def clear_old_results(messages: Sequence[Message], keep_last: int | None = 2) -> list[Message]:
    """Return a copy in which all but the newest `keep_last` tool results are stubs. None keeps everything."""
    if keep_last is None:
        return list(messages)
    results = [i for i, m in enumerate(messages) if m["role"] == "tool" and not m.get("is_error")]
    plans = [i for i in results if messages[i]["name"] in SUPERSEDED]
    clearable = [i for i in results if messages[i]["name"] not in NEVER_CLEARED | SUPERSEDED]
    old = set(clearable[:-keep_last] if keep_last else clearable) | set(plans[:-1])
    view = []
    for i, m in enumerate(messages):
        if i in old:
            stub = f"[cleared to save context: {m['name']} returned {len(m['content'])} characters. Call it again if you need the details.]"
            view.append({**m, "content": stub})
        else:
            view.append(m)
    return view


def view_tokens(messages: Sequence[Message]) -> int:
    return sum(estimate_tokens(str(m.get("content", ""))) for m in messages)
