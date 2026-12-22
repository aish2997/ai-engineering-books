"""What each way of working costs, and what it gets right.

Run from the code/ folder:  python -m ch05.compare_cost
"""

from agentkit import run_agent
from common import ScriptedModel, get_model

from .analyst import SYSTEM, TASK, TodoList, Usage, grade, verify
from .kvartal import KvartalWorld
from .plan_execute import run_plan_execute
from .run_todo import PLAN_FIRST
from .run_verify import REFLECT, run_verified
from .scripted import naive_policy, todo_policy


def row(label: str, usage: Usage, report: str, world: KvartalWorld) -> None:
    right, total = grade(report, world)
    print(f"{label:<28}{usage.model_calls:>6}{usage.tool_calls:>7}{usage.input_tokens:>9}{usage.output_tokens:>8}{right:>7}/{total}")


def main() -> None:
    print(f"{'approach':<28}{'model':>6}{'tool':>7}{'tokens':>9}{'tokens':>8}{'cells':>10}")
    print(f"{'':<28}{'calls':>6}{'calls':>7}{'in':>9}{'out':>8}{'right':>10}")

    world, usage = KvartalWorld(), Usage()
    first = run_agent(get_model(ScriptedModel(naive_policy)), world.tools(), TASK, system=SYSTEM, max_steps=40)
    usage.add(first)
    row("no plan", usage, first.final, world)

    reflected = run_agent(get_model(ScriptedModel(naive_policy)), world.tools(), REFLECT, system=SYSTEM, messages=first.messages)
    usage.add(reflected)
    row("no plan + reflection", usage, reflected.final, world)

    world, usage = KvartalWorld(), Usage()
    runs, _ = run_verified(get_model(ScriptedModel(naive_policy)), world.tools(), TASK, SYSTEM, verify)
    for r in runs:
        usage.add(r)
    row("no plan + verifier", usage, runs[-1].final, world)

    world, usage, todos = KvartalWorld(), Usage(), TodoList()
    runs, _ = run_verified(get_model(ScriptedModel(todo_policy)), [*world.tools(), *todos.tools()], TASK, SYSTEM + PLAN_FIRST, verify)
    for r in runs:
        usage.add(r)
    row("to-do list + verifier", usage, runs[-1].final, world)

    world = KvartalWorld()
    out = run_plan_execute(world, verbose=False)
    row("plan-and-execute", out.usage, out.report, world)


if __name__ == "__main__":
    main()
