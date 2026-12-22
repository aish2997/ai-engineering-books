"""The same request through the workflow and through the agent, side by side.

Run from the code/ folder:  python -m ch01.compare
"""

from ch01 import job2_workflow, job3_agent
from common import ScriptedModel, get_model
from worlds.helpline import HelplineWorld


def row(label: str, calls: int, tokens: int, result: str) -> None:
    print(f"  {label:<9} model calls: {calls}   tokens: {tokens:>5}   {result}")


def main() -> None:
    for name, message in [("standard return", job3_agent.STANDARD_RETURN), ("complaint", job3_agent.COMPLAINT)]:
        print(f"{name}: {message[:60]}...")
        world = HelplineWorld()
        outcome = job2_workflow.process_return(get_model(ScriptedModel(job2_workflow.scripted)), world, message)
        row("workflow", outcome.model_calls, outcome.tokens, f"{outcome.decision}; refunds {[r['amount'] for r in world.refunds]}")
        world = HelplineWorld()
        run = job3_agent.handle(get_model(ScriptedModel(job3_agent.scripted)), world, message)
        changed = "address changed" if world.orders["A-1004"]["address"].startswith("5 Lake") else "address unchanged"
        row("agent", run.model_calls, run.input_tokens + run.output_tokens, f"{run.stop_reason}; refunds {[r['amount'] for r in world.refunds]}; {changed}")
        print()


if __name__ == "__main__":
    main()
