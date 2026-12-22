"""Version 2: the Helpline agent as a LangGraph state graph.

Run from the code/ folder:  python -m ch09.with_langgraph
"""

from __future__ import annotations

from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.utils.function_calling import convert_to_openai_tool
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode

from ch09.helpline_case import SYSTEM_PROMPT, Outcome, make_tools, run_all, scripted_model
from common.llm import ToolCall
from worlds.helpline import HelplineWorld

# --- the agent ------------------------------------------------------------------


def error_text(exc: Exception) -> str:
    return f"error: {exc}"


def build_graph(chat_model: BaseChatModel, world: HelplineWorld, checkpointer: Any = None, tool_node: ToolNode | None = None):
    tools = make_tools(world)
    model = chat_model.bind_tools(tools)

    def call_model(state: MessagesState) -> dict:
        reply = model.invoke([SystemMessage(SYSTEM_PROMPT), *state["messages"]])
        return {"messages": [reply]}

    def should_continue(state: MessagesState) -> str:
        return "tools" if state["messages"][-1].tool_calls else END

    graph = StateGraph(MessagesState)
    graph.add_node("model", call_model)
    graph.add_node("tools", tool_node or ToolNode(tools, handle_tool_errors=error_text))
    graph.add_edge(START, "model")
    graph.add_conditional_edges("model", should_continue, ["tools", END])
    graph.add_edge("tools", "model")
    return graph.compile(checkpointer=checkpointer)


def run(task: str, world: HelplineWorld) -> Outcome:
    graph = build_graph(ScriptedChatModel(), world)
    state = graph.invoke({"messages": [HumanMessage(task)]}, config={"recursion_limit": 20})
    messages = state["messages"]
    status = {m.tool_call_id: m.status for m in messages if isinstance(m, ToolMessage)}
    calls = [(tc["name"], tc["args"], status[tc["id"]] == "error")
             for m in messages if isinstance(m, AIMessage) for tc in m.tool_calls]
    return Outcome(calls=calls, final=messages[-1].content)


# --- offline: a chat model that asks the book's scripted model -------------------


class ScriptedChatModel(BaseChatModel):
    """A LangChain chat model whose replies come from `common.llm.ScriptedModel`."""

    tool_specs: list[dict] = []
    inner: Any = None

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def bind_tools(self, tools: Any, **kwargs: Any) -> "ScriptedChatModel":
        specs = [convert_to_openai_tool(t)["function"] for t in tools]
        specs = [{"name": s["name"], "description": s["description"], "input_schema": s["parameters"]} for s in specs]
        return ScriptedChatModel(tool_specs=specs, inner=scripted_model())

    def _generate(self, messages: list[BaseMessage], stop: Any = None, run_manager: Any = None, **kwargs: Any) -> ChatResult:
        system = "".join(m.content for m in messages if isinstance(m, SystemMessage))
        reply = self.inner.chat([_to_book(m) for m in messages if not isinstance(m, SystemMessage)], system=system, tools=self.tool_specs)
        tool_calls = [{"name": tc.name, "args": tc.args, "id": tc.id, "type": "tool_call"} for tc in reply.tool_calls]
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=reply.text, tool_calls=tool_calls))])


def _to_book(m: BaseMessage) -> dict:
    if isinstance(m, ToolMessage):
        return {"role": "tool", "tool_call_id": m.tool_call_id, "name": m.name, "content": m.content}
    if isinstance(m, AIMessage):
        return {"role": "assistant", "content": m.content,
                "tool_calls": [ToolCall(tc["name"], tc["args"], tc["id"]) for tc in m.tool_calls]}
    return {"role": "user", "content": m.content}


if __name__ == "__main__":
    run_all(run)
