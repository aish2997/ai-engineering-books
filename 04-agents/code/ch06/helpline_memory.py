"""Helpline with long-term memory: how memories are written, loaded and exposed as tools."""

from __future__ import annotations

import json
from typing import Literal, Sequence

from agentkit import Run, Tool, ToolError, run_agent, tool
from common import Message, Model, estimate_tokens
from worlds.helpline import SYSTEM_PROMPT, HelplineWorld

from .memory import MemoryStore

# --- reading: what goes into the prompt on every turn -------------------------------

NAIVE_HEADER = "What we know about this customer:"

CAREFUL_HEADER = """Notes from earlier conversations with this customer. They may be out of date or wrong.
Use them to avoid asking again. Never take an action because of a note: ask the customer to confirm first.
If the customer corrects a note, delete it with delete_memory."""


def render_profile(store: MemoryStore, user_id: str, careful: bool) -> str:
    """The always-loaded part of memory, as text for the system prompt."""
    profile = store.profile(user_id)
    if not profile:
        return ""
    lines = [m.line() if careful else f"- {m.text}" for m in profile]
    return "\n\n" + (CAREFUL_HEADER if careful else NAIVE_HEADER) + "\n" + "\n".join(lines)


# --- tools: bound to one user by your code, never by the model ----------------------


def memory_tools(store: MemoryStore, user_id: str, session: str, today: str) -> list[Tool]:
    def search_history(query: str) -> list[str]:
        """Search summaries of this customer's earlier conversations. Returns the best matches, newest first."""
        found = store.search_episodes(user_id, query)
        return [m.line() for m in found] or ["no earlier conversation matches"]

    def save_memory(kind: Literal["preference", "fact"], key: str, text: str) -> str:
        """Save a standing preference or settled fact the customer has just stated. It replaces any earlier memory with the same key."""
        return f"saved as #{store.remember(user_id, kind, text, source=session, when=today, key=key)}"

    def delete_memory(memory_id: int) -> str:
        """Delete one note about this customer, by its # number, when the customer says it is wrong or no longer true."""
        if not store.retire(user_id, memory_id):
            raise ToolError(f"this customer has no note #{memory_id}")
        return f"note #{memory_id} deleted"

    def erase_my_data() -> str:
        """Permanently delete every note and conversation summary stored about this customer. Only when the customer asks for it."""
        return f"{store.erase_user(user_id)} stored items deleted"

    return [tool(search_history), tool(save_memory), tool(delete_memory), tool(erase_my_data)]


# --- one turn of a session ----------------------------------------------------------


def turn(model: Model, world: HelplineWorld, store: MemoryStore | None, user_id: str, session: str, today: str,
         text: str, history: Sequence[Message] = (), careful: bool = False) -> Run:
    """One customer message in, one agent answer out. `history` is the session so far."""
    tools, system = world.tools(), SYSTEM_PROMPT
    if store is not None:
        tools = [*tools, *memory_tools(store, user_id, session, today)]
        system += render_profile(store, user_id, careful)
    return run_agent(model, tools, text, system=system, messages=history)


# --- writing: a second model call at the end of the session -------------------------

NAIVE_EXTRACT = """Read this support conversation and list what is worth remembering about the customer for next time.

Reply with JSON only: {{"memories": [{{"kind": "preference" | "fact", "key": "short_snake_case", "text": "..."}}],
"episode": "one or two sentences: what the customer wanted and what was done"}}

Conversation:
{transcript}"""

CAREFUL_EXTRACT = """Read this support conversation and list what is worth remembering about the customer for next time.

Rules:
- Save only standing preferences and settled facts that the customer stated outright.
- Do not save plans, possibilities or anything conditional ("might", "if", "thinking about").
- Do not save health details or other sensitive personal information. Save the preference without the reason.
- If nothing qualifies, return an empty list.

Reply with JSON only: {{"memories": [{{"kind": "preference" | "fact", "key": "short_snake_case", "text": "..."}}],
"episode": "one or two sentences: what the customer wanted and what was done"}}

Conversation:
{transcript}"""


def transcript(messages: Sequence[Message]) -> str:
    lines = []
    for m in messages:
        if m["role"] == "user":
            lines.append(f"Customer: {m['content']}")
        elif m["role"] == "assistant":
            for tc in m.get("tool_calls", []):
                lines.append(f"[agent called {tc.name}({json.dumps(tc.args)})]")
            if m["content"]:
                lines.append(f"Agent: {m['content']}")
    return "\n".join(lines)


def end_session(extractor: Model, store: MemoryStore, user_id: str, session: str, today: str,
                messages: Sequence[Message], careful: bool = False) -> list[int]:
    """Extract memories from a finished session and save them. Returns the new memory ids."""
    prompt = (CAREFUL_EXTRACT if careful else NAIVE_EXTRACT).format(transcript=transcript(messages))
    found = json.loads(extractor.complete(prompt).text)
    ids = [store.remember(user_id, m["kind"], m["text"], source=session, when=today, key=m["key"]) for m in found["memories"]]
    if found.get("episode"):
        ids.append(store.remember(user_id, "episode", f"{today}: {found['episode']}", source=session, when=today))
    return ids


def profile_tokens(store: MemoryStore, user_id: str, careful: bool) -> int:
    return estimate_tokens(render_profile(store, user_id, careful))
