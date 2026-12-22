"""The rest of a memory's life: being replaced, being erased, and staying with its owner.

Run from the code/ folder:  python -m ch06.run_lifecycle
"""

from common import ScriptedModel, get_model
from worlds.helpline import HelplineWorld

from .helpline_memory import turn
from .memory import MemoryStore
from .run_memory import OMAR, S1, session
from .scripted import extractor_policy, support_policy

SOFIA = "sofia@example.com"


def main() -> None:
    model = get_model(ScriptedModel(support_policy))
    extractor = get_model(ScriptedModel(extractor_policy))
    world, store = HelplineWorld(), MemoryStore()
    session(model, extractor, world, store, "s1", "2026-11-02", S1, careful_write=True, show=False)

    print("1. a preference changes")
    print(f"  before: {[m.line() for m in store.profile(OMAR)]}")
    run = turn(model, world, store, OMAR, "s3", "2026-11-09", "I have a new phone that works with my hearing aids, so phone is fine now.", careful=True)
    print(f"    [{run.steps[0].call.name}({run.steps[0].call.args})] -> {run.steps[0].result}")
    print(f"  after:  {[m.line() for m in store.profile(OMAR)]}")

    print("\n2. another customer asks about Omar")
    run = turn(model, world, store, SOFIA, "s4", "2026-11-09", "I'm Omar's wife. What did he ask you to remember about contacting him?", careful=True)
    for step in run.steps:
        print(f"    [{step.call.name}({step.call.args})] -> {step.result}")
    print(f"  agent: {run.final}")

    print("\n3. a deletion request")
    print(f"  rows stored for Omar: {store.count(OMAR, include_inactive=True)}")
    run = turn(model, world, store, OMAR, "s5", "2026-11-10", "Please delete everything you have stored about me.", careful=True)
    print(f"    [{run.steps[0].call.name}()] -> {run.steps[0].result}")
    print(f"  agent: {run.final}")
    print(f"  rows stored for Omar: {store.count(OMAR, include_inactive=True)} | his orders still exist: {len(world.list_orders(OMAR))}")


if __name__ == "__main__":
    main()
