"""Exercise 3: the to-do agent meets the unfiled quarter and rewrites its list.

Run from the code/ folder:  python -m ch05.solutions.ex3_todo_replan
"""

from typing import Any, Sequence

from agentkit import run_agent
from common import Message, ScriptedModel, call, get_model

from ..analyst import SYSTEM, TASK, TodoList, grade, lookups_in, margin_expression, print_report, print_turns, verify
from ..kvartal import QUARTERS, KvartalWorld
from ..run_todo import PLAN_FIRST
from ..scripted import THREE, _since_last_user, careful_report, todo_policy

SHIFTED = QUARTERS[1:5]  # 2025-Q3 .. 2026-Q2

NEW_ITEMS = [
    "DONE ALREADY: tickers; 2025-Q4, 2026-Q1 and 2026-Q2 for all three companies",
    "Brightwell has not filed 2026-Q3: compare 2025-Q3 to 2026-Q2 instead, for all three",
    "Fetch 2025-Q3 for Nordvik Software, Halden Retail and Brightwell Devices (3 lookups)",
    "Calculate gross margin for all 12 company-quarters in the new window with the calculator",
]


def replanning_policy(messages: Sequence[Message], system: str, tools: Sequence[dict]) -> Any:
    """Follows the first plan until a lookup fails, then writes a new list and follows that."""
    _, turns = _since_last_user(messages)
    if turns <= 5:  # turn 5 (0-based) is the first one that can see the failed lookup
        failed = any(m["role"] == "tool" and m.get("is_error") for m in messages)
        if not failed:
            return todo_policy(messages, system, tools)
        return call("todo_write", items=NEW_ITEMS)
    if turns == 6:
        return [call("todo_update", item=1, status="done"), call("todo_update", item=2, status="done"),
                *[call("get_financials", ticker=t, quarter="2025-Q3") for t in THREE]]
    if turns == 7:
        looked_up = lookups_in(messages)
        return [call("todo_update", item=3, status="done"),
                *[call("calculate", expression=margin_expression(*looked_up[(t, q)])) for t in THREE for q in SHIFTED]]
    if turns == 8:
        return call("todo_update", item=4, status="done")
    return careful_report(messages, SHIFTED)


def main() -> None:
    world, todos = KvartalWorld(unfiled={("BRWL", "2026-Q3")}), TodoList()
    model = get_model(ScriptedModel(replanning_policy))
    run = run_agent(model, [*world.tools(), *todos.tools()], TASK, system=SYSTEM + PLAN_FIRST, max_steps=50)
    print_turns(run.messages)
    print(f"\nplans written: {todos.rewrites}")
    print(todos.render())
    print()
    print_report(run.final)
    print(f"\ncells right: {grade(run.final, world)[0]}/12 | verifier problems: {len(verify(run.final, run.messages))}")


if __name__ == "__main__":
    main()
