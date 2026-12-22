"""The chapter's three mechanisms as Anthropic API requests.

Written from Anthropic's documentation and the SDK reference (checked
1 December 2026). `python -m ch07.anthropic_context` only builds the request
arguments and checks them against the installed SDK's method signature; it
sends nothing. Call `send(...)` yourself, with an API key set, to run it.
"""

from __future__ import annotations

import inspect
from typing import Any

MODEL = "claude-opus-5-5"

COMPACTION_INSTRUCTIONS = """Summarise this coding session so that work can continue from the summary alone.
Copy every rule or limit the user gave, word for word. List the files changed,
the result of the latest test run, and what remains to be done.
Leave out file contents and tool output."""


def cached_request(system: str, tools: list[dict], messages: list[dict]) -> dict[str, Any]:
    """Prompt caching for a loop: one fixed breakpoint, one that moves."""
    return {
        "model": MODEL,
        "max_tokens": 16000,
        # Fixed breakpoint: caches the tool definitions and the system prompt.
        "system": [{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
        "tools": tools,
        "messages": messages,
        # Automatic caching: a breakpoint on the last cacheable block, moved
        # forward by the API as the conversation grows.
        "cache_control": {"type": "ephemeral"},
    }


def clearing_request(system: str, tools: list[dict], messages: list[dict]) -> dict[str, Any]:
    """Context editing: the API blanks old tool results before the model sees them."""
    return {
        **cached_request(system, tools, messages),
        "betas": ["context-management-2025-06-27"],
        "context_management": {
            "edits": [
                {
                    "type": "clear_tool_uses_20250919",
                    "trigger": {"type": "input_tokens", "value": 30000},
                    "keep": {"type": "tool_uses", "value": 5},
                    # Skip the clear unless it removes this much: each clear
                    # rewrites the cached prefix, so make each one count.
                    "clear_at_least": {"type": "input_tokens", "value": 10000},
                }
            ]
        },
    }


def compacting_request(system: str, tools: list[dict], messages: list[dict]) -> dict[str, Any]:
    """Compaction at a token threshold: the API summarises older turns itself."""
    return {
        **cached_request(system, tools, messages),
        "betas": ["compact-2026-01-12"],
        "context_management": {
            "edits": [
                {
                    "type": "compact_20260112",
                    "trigger": {"type": "input_tokens", "value": 100000},
                    "instructions": COMPACTION_INSTRUCTIONS,
                }
            ]
        },
    }


def send(request: dict[str, Any], messages: list[dict]) -> Any:
    """Send one request and keep the history the way the API needs it."""
    import anthropic

    client = anthropic.Anthropic()  # reads the API key from the environment
    response = client.beta.messages.create(**request)
    # Append the whole content list, not only its text: a `compaction` block
    # in it is what tells the API to ignore everything that came before.
    messages.append({"role": "assistant", "content": response.content})
    usage = response.usage
    print(f"read {usage.cache_read_input_tokens}, written {usage.cache_creation_input_tokens}, full price {usage.input_tokens}")
    for edit in getattr(response.context_management, "applied_edits", None) or []:
        print("applied:", edit)
    return response


def main() -> None:
    import anthropic

    tools = [{"name": "run_tests", "description": "Run the project's test suite.", "input_schema": {"type": "object", "properties": {}, "required": []}}]
    messages = [{"role": "user", "content": "Add promo codes to checkout."}]
    create = inspect.signature(anthropic.Anthropic(api_key="not-a-real-key").beta.messages.create)
    for build in (cached_request, clearing_request, compacting_request):
        request = build("You are Buildr.", tools, messages)
        create.bind(**request)  # raises TypeError on an argument the SDK does not know
        print(f"{build.__name__}: arguments accepted by anthropic {anthropic.__version__}: {', '.join(sorted(request))}")


if __name__ == "__main__":
    main()
