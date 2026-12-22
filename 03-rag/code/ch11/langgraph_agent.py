"""The same search agent as a LangGraph graph, with a fake chat model.

Needs `pip install -r ch11/requirements.txt`. Run from code/:
    python -m ch11.langgraph_agent
"""

from __future__ import annotations

from typing import Any, Literal

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langgraph.errors import GraphRecursionError
from langgraph.graph import END, START, MessagesState, StateGraph

from common import ToolCall

from .agent import BUDGET_MESSAGE, DATA_RULE, SYSTEM, wrap
from .case import QUESTION
from .policy import search_policy
from .tools import TOOL_SPECS, Library


class ScriptedChat(BaseChatModel):
    """A fake chat model: LangChain messages in, the book's scripted policy decides, an AIMessage out."""

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def _generate(self, messages: list[BaseMessage], stop: Any = None, run_manager: Any = None, **kwargs: Any) -> ChatResult:
        plain = []
        for m in messages:
            if isinstance(m, ToolMessage):
                plain.append({"role": "tool", "content": m.content})
            elif isinstance(m, AIMessage):
                plain.append({"role": "assistant", "content": m.content})
            else:
                plain.append({"role": "user", "content": m.content})
        response = search_policy()(plain, SYSTEM + DATA_RULE, TOOL_SPECS)
        if isinstance(response, str):
            message = AIMessage(content=response)
        else:
            calls = response if isinstance(response, list) else [response]
            start = sum(isinstance(m, ToolMessage) for m in messages)
            message = AIMessage(content="", tool_calls=[{"name": c.name, "args": c.args, "id": f"call_{start + i + 1}"}
                                                        for i, c in enumerate(calls)])
        return ChatResult(generations=[ChatGeneration(message=message)])


class State(MessagesState):
    searches: int  # the budget lives in the graph's state, next to the messages


def build_graph(library: Library, max_searches: int = 8):
    model = ScriptedChat()

    def llm_call(state: State) -> dict:
        return {"messages": [model.invoke(state["messages"])]}

    def tool_node(state: State) -> dict:
        results, searches = [], state.get("searches", 0)
        for tc in state["messages"][-1].tool_calls:
            if tc["name"] == "search" and searches >= max_searches:
                content = BUDGET_MESSAGE
            else:
                content = wrap(library.run(tc["name"], tc["args"]))
                searches += tc["name"] == "search"
            results.append(ToolMessage(content=content, tool_call_id=tc["id"]))
        return {"messages": results, "searches": searches}

    def should_continue(state: State) -> Literal["tool_node", "__end__"]:
        return "tool_node" if state["messages"][-1].tool_calls else END

    builder = StateGraph(State)
    builder.add_node("llm_call", llm_call)
    builder.add_node("tool_node", tool_node)
    builder.add_edge(START, "llm_call")
    builder.add_conditional_edges("llm_call", should_continue, ["tool_node", END])
    builder.add_edge("tool_node", "llm_call")
    return builder.compile()


def main() -> None:
    agent = build_graph(Library())
    state = agent.invoke({"messages": [HumanMessage(content=QUESTION)], "searches": 0})
    for m in state["messages"]:
        if isinstance(m, AIMessage) and m.tool_calls:
            for tc in m.tool_calls:
                print(f"llm_call  -> {tc['name']}({tc['args']})")
        elif isinstance(m, ToolMessage):
            print(f"tool_node -> {len(m.content):,} characters")
    print("answer:", state["messages"][-1].content)
    print("searches:", state["searches"])

    try:  # each node run is one step; 3 steps are not enough for this question
        agent.invoke({"messages": [HumanMessage(content=QUESTION)], "searches": 0}, {"recursion_limit": 3})
    except GraphRecursionError as error:
        print("with recursion_limit=3:", type(error).__name__)


if __name__ == "__main__":
    main()
