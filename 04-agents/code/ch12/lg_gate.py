"""The same approval gate with LangGraph: `interrupt` pauses, a checkpointer saves, `Command(resume=...)` continues.

Needs the packages in ch12/requirements.txt. Run from the code/ folder, as two separate processes:

    python -m ch12.lg_gate start split
    python -m ch12.lg_gate resume approve
"""

from __future__ import annotations

import operator
import sys
from dataclasses import asdict
from datetime import datetime
from typing import Annotated, Any, TypedDict

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from agentkit import execute
from common import ToolCall
from worlds.helpline import SYSTEM_PROMPT

from . import store
from .agent import TASKS, helpline_model
from .gate import PER_ORDER, build_request, format_request

NOW = datetime(2026, 11, 2, 9, 14)
CONFIG = {"configurable": {"thread_id": "ticket-A-1007"}}


class State(TypedDict):
    messages: Annotated[list[dict[str, Any]], operator.add]  # the reducer appends what a node returns
    pending: list[dict[str, Any]]  # tool calls the model asked for that have no result yet


def call_model(state: State) -> dict[str, Any]:
    world = store.load_world()
    reply = helpline_model().chat([store._decode(m) for m in state["messages"]], system=SYSTEM_PROMPT,
                                  tools=[t.spec() for t in world.tools()])
    calls = [asdict(tc) for tc in reply.tool_calls]
    return {"messages": [{"role": "assistant", "content": reply.text, "tool_calls": calls}], "pending": calls}


def run_tool(state: State) -> dict[str, Any]:
    """Runs ONE tool call. Everything above `interrupt` runs again on resume, so nothing above it may change anything."""
    tc = ToolCall(**state["pending"][0])
    world = store.load_world()
    reasons = PER_ORDER.check(tc, world)
    if reasons:
        task = state["messages"][0]["content"]
        decision = interrupt(build_request("lg", task, tc, reasons, world, NOW))  # pauses here the first time
        if decision["action"] == "reject":
            text = f"error: rejected by a human reviewer. The action was not run. Reason: {decision.get('note', '')}"
            return {"messages": [{"role": "tool", "tool_call_id": tc.id, "name": tc.name, "content": text, "is_error": True}],
                    "pending": state["pending"][1:]}
        tc.args.update(decision.get("changes", {}))
    result, is_error = execute({t.name: t for t in world.tools()}, tc)
    store.save_world(world)
    message = {"role": "tool", "tool_call_id": tc.id, "name": tc.name, "content": result}
    return {"messages": [message | ({"is_error": True} if is_error else {})], "pending": state["pending"][1:]}


def after_model(state: State) -> str:
    return "run_tool" if state["pending"] else END


def after_tool(state: State) -> str:
    return "run_tool" if state["pending"] else "call_model"


def build_graph(checkpointer: Any) -> Any:
    builder = StateGraph(State)
    builder.add_node("call_model", call_model)
    builder.add_node("run_tool", run_tool)
    builder.add_edge(START, "call_model")
    builder.add_conditional_edges("call_model", after_model)
    builder.add_conditional_edges("run_tool", after_tool)
    return builder.compile(checkpointer=checkpointer)


def report(result: dict[str, Any]) -> None:
    for m in result["messages"]:
        if m["role"] == "tool":
            print(f"   {m['name']} -> {m['content'][:80]}")
    if result.get("__interrupt__"):
        print("paused at interrupt; the payload it carries:\n")
        print(format_request(result["__interrupt__"][0].value))
    else:
        print(f"final: {result['messages'][-1]['content']}")
    print(f"refunds in the shop's records: {[(r['order_id'], r['amount']) for r in store.load_world().refunds]}")


def main() -> None:
    command = sys.argv[1]
    store.VAR.mkdir(parents=True, exist_ok=True)
    with SqliteSaver.from_conn_string(str(store.VAR / "langgraph.sqlite")) as checkpointer:
        graph = build_graph(checkpointer)
        if command == "start":
            task = {"role": "user", "content": TASKS[sys.argv[2]]}
            report(graph.invoke({"messages": [task], "pending": []}, config=CONFIG))
        elif command == "resume":
            snapshot = graph.get_state(CONFIG)
            print(f"loaded thread from disk: next node {snapshot.next}, {len(snapshot.values['messages'])} messages")
            decision = {"action": sys.argv[2], "note": " ".join(sys.argv[3:])}
            report(graph.invoke(Command(resume=decision), config=CONFIG))


if __name__ == "__main__":
    main()
