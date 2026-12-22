"""On resume, LangGraph runs the interrupted node again from its first line.

Needs the packages in ch12/requirements.txt. Run from the code/ folder:  python -m ch12.lg_rerun
"""

from typing import TypedDict

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

payments: list[str] = []


class State(TypedDict):
    approved: bool


def pay_then_ask(state: State) -> dict:
    payments.append("paid $164.50")  # a side effect ABOVE the interrupt
    approved = interrupt("Pay the second $164.50?")
    return {"approved": approved}


def main() -> None:
    builder = StateGraph(State)
    builder.add_node("pay_then_ask", pay_then_ask)
    builder.add_edge(START, "pay_then_ask")
    builder.add_edge("pay_then_ask", END)
    graph = builder.compile(checkpointer=InMemorySaver())
    config = {"configurable": {"thread_id": "t1"}}

    graph.invoke({"approved": False}, config=config)
    print(f"after the pause:  {payments}")
    graph.invoke(Command(resume=True), config=config)
    print(f"after the resume: {payments}")


if __name__ == "__main__":
    main()
