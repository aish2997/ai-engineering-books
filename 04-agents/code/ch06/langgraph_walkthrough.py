"""LangGraph persistence: a checkpointer for each thread's state, a store for memory across threads.

Needs `langgraph` and `langgraph-checkpoint-sqlite` (see requirements.txt). Runs offline:
the model is a LangChain fake chat model that returns canned replies.

Run from the code/ folder:  python -m ch06.langgraph_walkthrough
"""

from __future__ import annotations

import sqlite3
import tempfile
from dataclasses import dataclass
from pathlib import Path

from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage, SystemMessage
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.runtime import Runtime
from langgraph.store.memory import InMemoryStore

model = FakeMessagesListChatModel(responses=[
    AIMessage("Understood: email only, no phone calls."),
    AIMessage("Your speaker refund of $58.23 was issued on 2 November."),
    AIMessage("Hello again. I'll keep to email, as you asked."),
    AIMessage("Hello. How can I help?"),
])


@dataclass
class Context:
    user_id: str  # set by your code for each run, never by the model. Store namespaces cannot contain "."


def chat(state: MessagesState, runtime: Runtime[Context]) -> dict:
    """Call the model with this user's memories in the system prompt."""
    memories = runtime.store.search((runtime.context.user_id, "memories"))
    notes = "\n".join(f"- {m.value['text']}" for m in memories)
    print(f"    chat node: messages in the thread: {len(state['messages'])}, memories loaded: {len(memories)}")
    system = SystemMessage("You are Helpline." + (f"\nNotes about this customer:\n{notes}" if notes else ""))
    return {"messages": [model.invoke([system, *state["messages"]])]}


def write_memory(state: MessagesState, runtime: Runtime[Context]) -> dict:
    """Save a contact preference. A plain rule here; in production, a model call like end_session."""
    said = state["messages"][-2].content
    if "email only" in said:
        runtime.store.put((runtime.context.user_id, "memories"), "contact_channel", {"text": "Contact by email only, never by phone."})
    return {}


def build(checkpointer: SqliteSaver, store: InMemoryStore):
    builder = StateGraph(MessagesState, context_schema=Context)
    builder.add_node("chat", chat)
    builder.add_node("write_memory", write_memory)
    builder.add_edge(START, "chat")
    builder.add_edge("chat", "write_memory")
    builder.add_edge("write_memory", END)
    return builder.compile(checkpointer=checkpointer, store=store)


def say(graph, thread: str, user_id: str, text: str) -> None:
    config = {"configurable": {"thread_id": thread}}
    result = graph.invoke({"messages": [{"role": "user", "content": text}]}, config, context=Context(user_id=user_id))
    print(f"    agent: {result['messages'][-1].content}")


def main() -> None:
    store = InMemoryStore()
    with tempfile.TemporaryDirectory() as folder:
        db = str(Path(folder) / "threads.db")
        graph = build(SqliteSaver(sqlite3.connect(db, check_same_thread=False)), store)

        print("thread omar-1")
        say(graph, "omar-1", "cust-omar", "Please contact me by email only.")
        say(graph, "omar-1", "cust-omar", "Has my speaker refund gone through?")

        print("a new process opens the same database")
        graph = build(SqliteSaver(sqlite3.connect(db, check_same_thread=False)), store)
        config = {"configurable": {"thread_id": "omar-1"}}
        snapshot = graph.get_state(config)
        print(f"    thread omar-1 holds {len(snapshot.values['messages'])} messages; checkpoints saved: {len(list(graph.get_state_history(config)))}")

        print("thread omar-2: a new conversation, the same customer")
        say(graph, "omar-2", "cust-omar", "Hi, it's Omar again.")
        print("thread sofia-1: another customer")
        say(graph, "sofia-1", "cust-sofia", "Hi.")

        item = store.get(("cust-omar", "memories"), "contact_channel")
        print(f"store item: namespace={item.namespace} key={item.key} value={item.value}")


if __name__ == "__main__":
    main()
