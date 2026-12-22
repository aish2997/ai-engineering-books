"""Checkpoint a conversation after every turn, then resume it from a different process.

Run from the code/ folder:  python -m ch06.run_checkpoint
"""

import tempfile
from pathlib import Path

from agentkit import run_agent
from common import ScriptedModel, get_model
from worlds.helpline import SYSTEM_PROMPT, HelplineWorld

from .checkpoint import Checkpointer
from .scripted import support_policy

THREAD = "lin@example.com/2026-11-02/1"


def handle(db: Path, world: HelplineWorld, thread_id: str, text: str, resume: bool = True) -> str:
    """What a web server does for one incoming message: load, run one turn, save.

    Nothing is kept in the process between calls, so any server can take the next message.
    """
    checkpoints = Checkpointer(db)
    model = get_model(ScriptedModel(support_policy))
    history, _ = checkpoints.load(thread_id) if resume else ([], {})
    run = run_agent(model, world.tools(), text, system=SYSTEM_PROMPT, messages=history)
    seq = checkpoints.save(thread_id, run.messages)
    print(f"  loaded {len(history)} messages, saved checkpoint {seq} with {len(run.messages)}")
    return run.final


def main() -> None:
    world = HelplineWorld()  # the shop's own system: it outlives any one agent process
    with tempfile.TemporaryDirectory() as folder:
        db = Path(folder) / "checkpoints.db"
        print("14:02, server A")
        print(f"  agent: {handle(db, world, THREAD, 'Hi, I need to cancel order A-1004.')}")
        print("15:10, server B, after a deploy")
        print(f"  agent: {handle(db, world, THREAD, 'Yes please.')}")
        print(f"  order A-1004 is now: {world.orders['A-1004']['status']}")
        print(f"  checkpoints for the thread (seq, messages): {Checkpointer(db).history(THREAD)}")

        print("\nthe same reply with no checkpoint to load")
        world = HelplineWorld()
        print(f"  agent: {handle(db, world, 'another-thread', 'Yes please.', resume=False)}")


if __name__ == "__main__":
    main()
