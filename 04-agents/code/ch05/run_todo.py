"""The same task with a to-do list the agent writes first and ticks off.

Run from the code/ folder:  python -m ch05.run_todo
"""

from agentkit import Run, run_agent
from common import ScriptedModel, get_model

from .analyst import SYSTEM, TASK, TodoList, grade, print_report, print_turns, verify
from .kvartal import KvartalWorld
from .scripted import todo_policy

PLAN_FIRST = """

Before any other work, write your plan with todo_write. Mark each step done with todo_update as you finish it.
Steps that do not depend on each other can be requested in the same turn."""


def run_with_todos(world: KvartalWorld) -> tuple[Run, TodoList]:
    todos = TodoList()
    model = get_model(ScriptedModel(todo_policy))
    run = run_agent(model, [*world.tools(), *todos.tools()], TASK, system=SYSTEM + PLAN_FIRST, max_steps=40)
    return run, todos


def main() -> None:
    world = KvartalWorld()
    run, todos = run_with_todos(world)
    print_turns(run.messages)
    print(f"\nmodel calls: {run.model_calls} | tool calls: {len(run.steps)} | tokens in/out: {run.input_tokens}/{run.output_tokens}")
    print("\nto-do list at the end:")
    print(todos.render())
    print()
    print_report(run.final)
    right, total = grade(run.final, world)
    print(f"\ncells that match the filings: {right}/{total} | verifier problems: {len(verify(run.final, run.messages))} | open to-dos: {len(todos.open_items())}")


if __name__ == "__main__":
    main()
