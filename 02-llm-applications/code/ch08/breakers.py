"""Small changes that break an exact-prefix match, shown on a tool-using chat.

Each case sends request 1, then a request 2 that is "the same conversation one
turn later" with one thing changed, and reports what request 2 read from cache.

Run from the code/ folder:  python -m ch08.breakers
"""

from __future__ import annotations

import json

from ch08.cache_sim import Block, PromptCache, auto

TOOLS = {
    "lookup_order": {"description": "Look up one order by its number.", "parameters": {"order_id": "string"}},
    "issue_refund": {"description": "Refund an order.", "parameters": {"order_id": "string", "amount": "number"}},
}
SYSTEM = Block("Helpline system prompt and policy", 1_800)
HISTORY = [Block("user: Where is my order A-1001?", 300), Block("assistant: It shipped on Monday.", 500),
           Block("user: And when will it arrive?", 300)]
NEXT = [Block("assistant: Within 3-5 business days.", 400), Block("user: Thanks. Can I change the address?", 300)]


def tools_block(names: list[str]) -> Block:
    return Block(json.dumps({n: TOOLS[n] for n in names}), 900)


def second_request_reads(first: list[Block], second: list[Block]) -> tuple[int, int]:
    cache = PromptCache()
    cache.send(0, auto(first))
    usage = cache.send(30, auto(second))
    return usage.cache_read, usage.prompt_tokens


def main() -> None:
    tools = tools_block(["lookup_order", "issue_refund"])
    first = [tools, SYSTEM, *HISTORY]
    edited = [Block("user: Where is my order A-1001? (edited)", 300), *HISTORY[1:]]
    cases = [
        ("nothing changed, one turn appended", [tools, SYSTEM, *HISTORY, *NEXT]),
        ("tools sent in a different order", [tools_block(["issue_refund", "lookup_order"]), SYSTEM, *HISTORY, *NEXT]),
        ("today's date added to the system prompt", [tools, Block(SYSTEM.text + " Today is 2 December.", 1_810), *HISTORY, *NEXT]),
        ("first user message edited", [tools, SYSTEM, *edited, *NEXT]),
        ("oldest turn trimmed away", [tools, SYSTEM, *HISTORY[2:], *NEXT]),
    ]
    print(f"{'change between request 1 and request 2':<42}{'read from cache':>16}{'of prompt':>11}")
    for name, second in cases:
        read, prompt = second_request_reads(first, second)
        print(f"{name:<42}{read:>16,}{prompt:>11,}")


if __name__ == "__main__":
    main()
