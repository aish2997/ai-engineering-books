"""The analyst agent with no plan: think, act, observe, one call at a time.

Run from the code/ folder:  python -m ch05.run_no_plan
"""

from agentkit import Run, run_agent
from common import ScriptedModel, get_model

from .analyst import SYSTEM, TASK, grade, print_report, print_turns, verify
from .kvartal import KvartalWorld
from .scripted import naive_policy


def run_naive(world: KvartalWorld) -> Run:
    model = get_model(ScriptedModel(naive_policy))
    return run_agent(model, world.tools(), TASK, system=SYSTEM, max_steps=40)


def main() -> None:
    world = KvartalWorld()
    run = run_naive(world)
    print(f"task: {TASK}\n")
    print_turns(run.messages)
    print(f"\nmodel calls: {run.model_calls} | tool calls: {len(run.steps)} | tokens in/out: {run.input_tokens}/{run.output_tokens}\n")
    print_report(run.final)
    right, total = grade(run.final, world)
    print(f"\ncells that match the filings: {right}/{total}")
    truth = world.true_margins(["HLDN", "BRWL"], ["2026-Q1", "2026-Q3"])
    print(f"true values: HLDN 2026-Q1 {truth['HLDN']['2026-Q1']}, BRWL 2026-Q3 {truth['BRWL']['2026-Q3']}")
    assert verify(run.final, run.messages)  # the verifier of a later section finds problems here


if __name__ == "__main__":
    main()
