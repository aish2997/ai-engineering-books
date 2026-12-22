"""Exercise 1: refuse a final answer while the to-do list has open items.

Run from the code/ folder:  python -m ch05.solutions.ex1_todo_gate
"""

from typing import Any, Sequence

from agentkit import Run, Tool, run_agent
from common import Message, Model, ScriptedModel, get_model

from ..analyst import SYSTEM, TASK, TodoList, calcs_in, lookups_in, margin_expression
from ..kvartal import KvartalWorld
from ..run_todo import PLAN_FIRST
from ..scripted import THREE, WINDOW, _since_last_user, careful_report, todo_policy
from common import call


def run_gated(model: Model, tools: Sequence[Tool], todos: TodoList, task: str, system: str, max_rounds: int = 2) -> list[Run]:
    """Run the agent; if it answers with open to-dos, send it back with the list."""
    runs = [run_agent(model, tools, task, system=system, max_steps=40)]
    for _ in range(max_rounds):
        if not todos.open_items():
            break
        nudge = "You answered, but these to-do items are still open:\n" + "\n".join(f"- {t}" for t in todos.open_items()) + "\nFinish them, then answer again."
        runs.append(run_agent(model, tools, nudge, system=system, max_steps=40, messages=runs[-1].messages))
    return runs


def early_stopper(messages: Sequence[Message], system: str, tools: Sequence[dict]) -> Any:
    """Like the to-do agent, but answers straight after the lookups, skipping the calculator."""
    latest, turns = _since_last_user(messages)
    if latest.startswith("You answered"):
        if turns == 0:
            looked_up = lookups_in(messages)
            return [call("calculate", expression=margin_expression(*looked_up[(t, q)])) for t in THREE for q in WINDOW]
        if turns == 1:
            return [call("todo_update", item=n, status="done") for n in (4, 5, 6)]
        return careful_report(messages)
    if turns == 5:
        return careful_report(messages)  # arithmetic done without the calculator
    return todo_policy(messages, system, tools)


def main() -> None:
    world, todos = KvartalWorld(), TodoList()
    model = get_model(ScriptedModel(early_stopper))
    runs = run_gated(model, [*world.tools(), *todos.tools()], todos, TASK, SYSTEM + PLAN_FIRST)
    print(f"first answer: {len(calcs_in(runs[0].messages))} calculations, then the gate sent the agent back {len(runs) - 1} time(s)")
    print(f"final answer: {len(calcs_in(runs[-1].messages))} calculations, open to-dos: {len(todos.open_items())}")
    print(todos.render())


if __name__ == "__main__":
    main()
