"""Helpline remembers Omar across sessions, and one of the memories is wrong.

Run from the code/ folder:  python -m ch06.run_memory
"""

from __future__ import annotations

from agentkit import Run
from common import Model, ScriptedModel, get_model
from worlds.helpline import HelplineWorld

from .helpline_memory import end_session, profile_tokens, render_profile, turn
from .memory import MemoryStore
from .scripted import extractor_policy, support_policy

OMAR = "omar@example.com"
S1 = [
    "Hi, it's Omar. The Bluetooth speaker from order A-1003 crackles at high volume and I'd like to return it. I have opened it.",
    "Thanks. For the future, please contact me by email only, never by phone: I'm hard of hearing. "
    "And I might send the keyboard from A-1005 back too, if my brother decides he doesn't want it.",
]
S2 = "Hi, it's Omar. Has the refund for my speaker gone through?"


def session(model: Model, extractor: Model, world: HelplineWorld, store: MemoryStore, name: str, today: str,
            texts: list[str], careful_read: bool = False, careful_write: bool = False, show: bool = True) -> Run:
    """One whole session: every customer turn, then the memory-writing call."""
    run = None
    for text in texts:
        run = turn(model, world, store, OMAR, name, today, text, history=run.messages if run else (), careful=careful_read)
        if show:
            print(f"  customer: {text}")
            for step in run.steps:
                print(f"    [{step.call.name}({', '.join(f'{k}={v!r}' for k, v in step.call.args.items())})]")
            print(f"  agent: {run.final}")
    end_session(extractor, store, OMAR, name, today, run.messages, careful=careful_write)
    return run


def show_memory(store: MemoryStore) -> None:
    for m in store.profile(OMAR) + store.search_episodes(OMAR, "speaker keyboard refund returned", limit=5):
        print(f"  {m.line()}")


def main() -> None:
    world, store = HelplineWorld(), MemoryStore()
    model = get_model(ScriptedModel(support_policy))
    extractor = get_model(ScriptedModel(extractor_policy))

    print("session s1, 2026-11-02")
    session(model, extractor, world, store, "s1", "2026-11-02", S1)
    print("\nmemory after s1")
    show_memory(store)
    print(f"\nloaded into every prompt ({profile_tokens(store, OMAR, careful=False)} tokens):{render_profile(store, OMAR, careful=False)}")

    print("\nsession s2, 2026-11-05")
    session(model, extractor, world, store, "s2", "2026-11-05", [S2])
    print(f"\nrefunds in the shop's system: {[(r['order_id'], r['amount']) for r in world.refunds]}")


if __name__ == "__main__":
    main()
