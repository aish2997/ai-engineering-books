"""Exercise 4: the reject path through the LangGraph version, as an offline test with an in-memory checkpointer.

Needs the packages in ch12/requirements.txt.
Run from the code/ folder:  python -m ch12.solutions.ex4_langgraph_reject
"""

import shutil

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from .. import store
from ..agent import TASKS
from ..lg_gate import build_graph


def main() -> None:
    shutil.rmtree(store.VAR, ignore_errors=True)
    graph = build_graph(InMemorySaver())
    config = {"configurable": {"thread_id": "test-reject"}}
    first = graph.invoke({"messages": [{"role": "user", "content": TASKS["tablet"]}], "pending": []}, config=config)
    assert first["__interrupt__"][0].value["action"]["args"]["amount"] == 249.0
    assert store.load_world().refunds == []

    decision = {"action": "reject", "note": "The order has not shipped. Cancel it instead of refunding it."}
    result = graph.invoke(Command(resume=decision), config=config)
    world = store.load_world()
    assert world.refunds == [] and world.orders["A-1009"]["status"] == "cancelled"
    print(f"refunds: {world.refunds}; order A-1009 is {world.orders['A-1009']['status']}")
    print(f"final: {result['messages'][-1]['content']}")
    shutil.rmtree(store.VAR, ignore_errors=True)


if __name__ == "__main__":
    main()
