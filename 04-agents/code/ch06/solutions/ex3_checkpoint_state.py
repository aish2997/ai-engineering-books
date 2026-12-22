"""Exercise 3: checkpoint the working state together with the messages.

Run from the code/ folder:  python -m ch06.solutions.ex3_checkpoint_state
"""

import tempfile
from dataclasses import asdict
from pathlib import Path

from agentkit import run_agent
from common import ScriptedModel, get_model
from worlds.helpline import SYSTEM_PROMPT, HelplineWorld

from ..checkpoint import Checkpointer
from ..run_scratchpad import TURNS, CaseState
from ..scripted import support_policy


def handle(db: Path, world: HelplineWorld, thread_id: str, text: str) -> str:
    """Load messages and state, run one turn, save both. History is cut to nothing to make the state do the work."""
    checkpoints = Checkpointer(db)
    _, saved = checkpoints.load(thread_id)
    state = CaseState(**saved) if saved else CaseState()
    model = get_model(ScriptedModel(support_policy))
    run = run_agent(model, world.tools(), text, system=SYSTEM_PROMPT + state.render(), on_step=state.record)
    checkpoints.save(thread_id, run.messages, asdict(state))
    return run.final


def main() -> None:
    world = HelplineWorld()
    with tempfile.TemporaryDirectory() as folder:
        db = Path(folder) / "checkpoints.db"
        for text in TURNS:
            answer = handle(db, world, "omar/1", text)
        print(f"agent, turn 3: {answer}")
        print(f"state in the last checkpoint: {Checkpointer(db).load('omar/1')[1]}")
        print(f"refunds: {[(r['order_id'], r['amount']) for r in world.refunds]}")


if __name__ == "__main__":
    main()
