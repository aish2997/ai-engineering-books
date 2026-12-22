"""Two fixes for the wrong memory: a rule for what gets written, and a frame for how memories are read.

Run from the code/ folder:  python -m ch06.run_fixed
"""

from common import ScriptedModel, get_model
from worlds.helpline import HelplineWorld

from .helpline_memory import profile_tokens, render_profile, turn
from .memory import MemoryStore
from .run_memory import OMAR, S1, S2, session, show_memory
from .scripted import extractor_policy, support_policy


def main() -> None:
    model = get_model(ScriptedModel(support_policy))
    extractor = get_model(ScriptedModel(extractor_policy))

    print("fix 1: a write rule (careful extraction, naive reading)")
    world, store = HelplineWorld(), MemoryStore()
    session(model, extractor, world, store, "s1", "2026-11-02", S1, careful_write=True, show=False)
    show_memory(store)
    run = session(model, extractor, world, store, "s2", "2026-11-05", [S2], careful_write=True, show=False)
    print(f"  s2 agent: {run.final}")
    print(f"  refunds: {[(r['order_id'], r['amount']) for r in world.refunds]}")

    print("\nfix 2: a read frame (naive extraction, careful reading)")
    world, store = HelplineWorld(), MemoryStore()
    session(model, extractor, world, store, "s1", "2026-11-02", S1, show=False)
    print(f"  loaded into every prompt ({profile_tokens(store, OMAR, careful=True)} tokens):{render_profile(store, OMAR, careful=True)}\n")
    run = turn(model, world, store, OMAR, "s2", "2026-11-05", S2, careful=True)
    print(f"  s2 agent: {run.final}")
    reply = "No, I'm keeping the keyboard."
    run = turn(model, world, store, OMAR, "s2", "2026-11-05", reply, history=run.messages, careful=True)
    print(f"  customer: {reply}")
    print(f"    [{run.steps[0].call.name}({run.steps[0].call.args})] -> {run.steps[0].result}")
    print(f"  agent: {run.final}")
    print(f"  refunds: {[(r['order_id'], r['amount']) for r in world.refunds]}")
    print(f"  live notes: {[m.key for m in store.profile(OMAR)]} | rows kept for the record: {store.count(OMAR, include_inactive=True)}")


if __name__ == "__main__":
    main()
