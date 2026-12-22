# Chapter 9: Orchestration frameworks compared

**What you will learn**

- What an orchestration framework does for you, and the three costs you pay for it.
- How the same small agent looks in your own loop, LangGraph, Pydantic AI, Google ADK and Microsoft Agent Framework.
- For each framework: its core abstraction, how tools are declared, where state lives, and how you test it without a model provider.
- What each one does by default when a tool raises an exception, and what it adds to the prompt without telling you.
- How to choose a framework for a team, and how to keep your tools and prompts portable so that the choice can be reversed.

Chapter 2 built the agent loop in one 201-line Python file. Every team that ships an agent then has to decide whether to keep that loop or adopt a library that provides it. This chapter makes the decision concrete. One small Helpline agent is built five times, each version is run on the same three customer messages, and the comparison rests on what the code and its output show.

All code is in `code/ch09/`. The four frameworks are extra dependencies, listed with exact versions in `code/ch09/requirements.txt`. Everything in this chapter was executed offline, with no provider account, in one Python 3.11 virtual environment.

## What a framework gives you

An **orchestration framework** is a library that owns the agent loop and the plumbing around it, so that you write tools, instructions and control flow, and it does the rest. "The rest" is six things:

1. **The loop.** Call the model, run the tool calls it asks for, append the results, repeat, stop. This is `run_agent` from chapter 2.
2. **Tool plumbing.** Turning a Python function into the name, description and JSON Schema the model reads; validating the arguments that come back; running several calls from one turn; turning the return value into a tool result.
3. **State.** Holding the message list during a run and, usually, saving it so that a conversation can continue later or resume after a crash (chapter 6 covers this in depth).
4. **Streaming.** Passing text and events to the caller as they are produced, so a user interface does not wait for the whole run.
5. **Tracing hooks.** Places where a tracing tool can record each model call and tool call with its timing and token counts (chapter 14).
6. **Integrations.** Adapters for many model providers, MCP servers (chapter 4), vector stores, and hosting platforms.

None of these is hard on its own. The loop is 25 lines. The value of a framework is that all six are already written, tested by other people's production traffic, and documented, so a new engineer can read the documentation instead of your code.

## What a framework costs

**Abstraction over the prompt.** The model's behaviour depends on the exact text and tool schemas it receives. A framework builds that request for you, and it may add to it. You will see below that one of the four frameworks appended a sentence to Helpline's system prompt, and that the four produce four different JSON Schemas from the same Python function. Neither is a bug. Both are things you can only know by looking at the request, and with a framework that takes a deliberate step.

**Upgrade churn.** Agent frameworks are young and move fast. Two of the four packages used here are on major version 2 and the other two have passed 1.0; code written from a tutorial a year old often does not run. During the writing of this chapter, code that expected Pydantic AI to record a tool retry as a separate retry part found that the installed version records it as an `outcome` field on the tool-return part instead. Pinning versions and reading changelogs becomes part of the job.

**Debugging through layers.** When your own loop misbehaves, the stack trace is in your code. When a framework run misbehaves, the trace passes through its scheduler, its middleware and its serialisation before it reaches your tool. The fix is usually one line; finding which line takes longer.

The rest of the chapter measures these gains and costs on one agent.

## Case: Helpline must pick a framework before hiring three engineers

Helpline, the support agent for an online electronics shop, runs today on the chapter 2 loop. Two engineers wrote it and know every line. The team is about to hire three more, and the lead, Priya, has a decision to make before they start: keep the home-grown loop, or move to a framework the new people may already know and can look up.

She sets one rule for the evaluation. No one argues from blog posts. They take the smallest agent that still has Helpline's real shape (look up an order, apply the return policy, then refund or escalate), build it once per candidate, and compare the code.

### The portable core

The first step is to separate what is Helpline from what is framework. `ch09/helpline_case.py` holds everything that must not change between versions, and it imports no framework:

```python
def make_tools(world: HelplineWorld) -> list[Callable[..., Any]]:
    """Four plain functions bound to one world. No framework imports."""

    def lookup_order(order_id: str) -> dict:
        """Get one order: items with prices and whether each was opened, status, days since delivery and total. Order ids look like A-1234."""
        return world.lookup_order(order_id)

    def get_policy(topic: str) -> str:
        """Get the shop's policy text on one topic: returns, refunds, shipping, warranty or orders."""
        return world.get_policy(topic)

    def issue_refund(order_id: str, amount: float, reason: str) -> dict:
        """Refund an amount in US dollars on an order. This moves real money and cannot be undone."""
        return world.issue_refund(order_id, amount, reason)

    def escalate_to_human(order_id: str, reason: str) -> dict:
        """Hand the case to a human support agent, with the reason. Use for refunds over $200 and anything outside policy."""
        return world.escalate_to_human(order_id, reason)

    return [lookup_order, get_policy, issue_refund, escalate_to_human]
```

A typed function with a docstring is the one tool format all five versions accept. The system prompt is the shared `SYSTEM_PROMPT` from `worlds/helpline.py`. The shop itself (`HelplineWorld`) raises `ToolError` with a message written for the model when an argument is wrong.

The three scenarios are customer messages:

```python
SCENARIOS: list[tuple[str, str]] = [
    ("unopened return", "I'd like to return the wireless mouse from order A-1001. It's still sealed."),
    ("opened return", "The webcam from order A-1008 isn't for me. I did open the box. Can I get a refund?"),
    ("large refund", "I want to send back the monitor from order 1007. I never unpacked it."),
]
```

The expected results follow from the shop's policy: a full $29.99 refund; a refund of $59.00 less the 15% restocking fee, which is $50.15; and no refund at all for the $329.00 monitor, because refunds over $200 need a human, so the case is escalated.

### A note on the scripted model

No real model runs in this chapter. `brain` in `helpline_case.py` is a policy function for the book's `ScriptedModel`: it reads the conversation and returns the next tool call or the final text, the way a careful model would. It has one deliberate flaw. It copies the order id exactly as the customer typed it, so in the third scenario it calls `lookup_order(order_id="1007")`, gets an error, and must correct itself to `A-1007`. That flaw is there to show how each framework carries a tool error back to the model.

Each framework needs a model object of its own type, so each version file ends with a short adapter that converts the framework's messages to the book's message format, asks the same scripted `brain`, and converts the reply back. The agent sections and the adapter sections are kept apart in every file. A live model would differ in the usual ways: its wording and sometimes its tool order would vary between runs, and it might not make the order-id mistake at all. The adapters pass the system prompt and tool specifications through to `get_model(...)`, so setting `AIBOOK_LIVE=1` routes the same requests to a live model, but that path was not run for this chapter; in real use you would give each framework its own provider model instead.

## Version 1: your own loop

```python
def run(task: str, world: HelplineWorld) -> Outcome:
    tools = [tool(fn) for fn in make_tools(world)]
    result = run_agent(scripted_model(), tools, task, system=SYSTEM_PROMPT, max_steps=8)
    calls = [(s.call.name, s.call.args, s.is_error) for s in result.steps]
    return Outcome(calls=calls, final=result.final)
```

`tool(fn)` builds the schema from type hints, `run_agent` is the loop, and the `Run` it returns holds every step. `Outcome` is a small dataclass shared by all five versions: the tool calls made, the final text, and afterwards the refunds and escalations recorded in the shop.

```text
$ python -m ch09.own_loop
[unopened return] I'd like to return the wireless mouse from order A-1001. It's still sealed.
     lookup_order(order_id='A-1001')
     issue_refund(order_id='A-1001', amount=29.99)
    final: I've refunded $29.99 for the wireless mouse. It will arrive within 5 business days.
    world: refunds=[['A-1001', 29.99]] escalations=[]
[opened return] The webcam from order A-1008 isn't for me. I did open the box. Can I get a refund?
     lookup_order(order_id='A-1008')
     get_policy(topic='returns')
     issue_refund(order_id='A-1008', amount=50.15)
    final: I've refunded $50.15 for the webcam after the 15% restocking fee for opened items. It will arrive within 5 business days.
    world: refunds=[['A-1008', 50.15]] escalations=[]
[large refund] I want to send back the monitor from order 1007. I never unpacked it.
   ! lookup_order(order_id='1007')
     lookup_order(order_id='A-1007')
     escalate_to_human(order_id='A-1007')
    final: A refund of $329.00 needs a colleague's approval, so I've passed your case to our support team. They will contact you.
    world: refunds=[] escalations=['A-1007']
```

The `!` marks the call that came back as an error. This output is the baseline. Each of the four framework versions below printed exactly the same text when run, so their output is not repeated.

- **Core abstraction:** a function, `run_agent`, and a record, `Run`.
- **Tools:** `@tool` on a typed function.
- **State:** the `messages` list, which you own and store wherever you like.
- **Offline testing:** `ScriptedModel`.
- **What you maintain:** `agentkit/core.py`, 201 lines, plus everything it does not do yet: streaming, persistence, tracing, parallel execution.

## Version 2: LangGraph

LangGraph models an agent as a **graph**: a set of steps and the allowed transitions between them. A **node** is one step, written as a function that reads the current state and returns an update to it. An **edge** says which node runs next; a conditional edge is a function that picks the next node by looking at the state. A **state graph** is a graph whose nodes all read and write one shared, typed state object. The agent loop from chapter 2 becomes a two-node cycle: a model node, a tools node, and an edge that goes round until the model stops asking for tools.

```python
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
```

`MessagesState` is a ready-made state with one key, `messages`, whose updates are appended instead of overwritten. `ToolNode` is a prebuilt node that runs the tool calls in the last message. Running the graph is `graph.invoke({"messages": [HumanMessage(task)]}, config={"recursion_limit": 20})`, and the result is the final state, from which the code reads the trajectory.

Three things stand out. First, you still write the loop, as wiring. That is the point of the design: the same primitives express a fixed workflow, an agent, or a mix (a classification node, then an agent, then an approval node), and chapters 6 and 12 use that for persistence and for pausing on a human. If all you need is the plain loop, the wiring is overhead, and the LangChain project documents a higher-level `create_agent` for that case. Second, the model is a LangChain chat model and the messages are LangChain message classes, so LangGraph brings `langchain-core` with it. Third, state is explicit. Pass a checkpointer to `compile` and a `thread_id` in the config, and the state is saved as the graph runs, so a later call with the same `thread_id` continues from it.

**Offline testing.** The documentation shows `GenericFakeChatModel` from `langchain_core`, which replays a fixed list of messages, with a two-line subclass to make `bind_tools` a no-op. That suits a test with a known script (exercise 2 uses it). To drive the graph from the book's policy function, this chapter instead subclasses `BaseChatModel` and implements `_generate`; that adapter is 25 lines.

- **Core abstraction:** a state graph of nodes and edges.
- **Tools:** typed functions (or `@tool`-decorated ones) passed to `bind_tools` and to `ToolNode`.
- **State:** a typed state object; persisted per thread by a checkpointer.
- **Offline testing:** a fake chat model; individual nodes can also be invoked on their own.

## Version 3: Pydantic AI

Pydantic AI's core abstraction is a typed `Agent` object. You create it once, attach tools with decorators, and call `run` or `run_sync`. The loop is inside.

```python
# No model here: it is supplied per run, so tests can pass a fake one.
agent = Agent(instructions=SYSTEM_PROMPT, deps_type=HelplineWorld, retries=2)


@agent.tool(description=DESCRIPTIONS["lookup_order"])
def lookup_order(ctx: RunContext[HelplineWorld], order_id: str) -> dict:
    return _recoverable(ctx.deps.lookup_order, order_id)

# ... get_policy, issue_refund and escalate_to_human follow the same pattern ...

def _recoverable(operation, *args):
    """Turn the shop's ToolError into the exception Pydantic AI sends back to the model."""
    try:
        return operation(*args)
    except ToolError as exc:
        raise ModelRetry(f"error: {exc}") from exc
```

The line to notice is `deps_type=HelplineWorld`. In the other versions the tools are closures created per world. Here the agent is a module-level object with no world in it, and each run supplies one: `agent.run_sync(task, deps=world, ...)`. Every tool receives it as `ctx.deps`. This is **dependency injection**: the things a tool needs at run time (a database connection, the current user, here the shop) are declared as a type on the agent and passed in per run, instead of being global or baked into the tool. The model never sees the `ctx` parameter. The benefit shows up in production code: one agent definition serves every request, each with its own user and connection, and a type checker verifies that tools use the dependency correctly.

Because the tools are written out with the context parameter, the four functions from `make_tools` are not reused directly; their descriptions are, through the `DESCRIPTIONS` dictionary. Passing plain functions with `tools=[...]` also works, and the error probe later in the chapter does that.

State is the message history. A run returns a result with `output` and `all_messages()`; to continue a conversation you pass earlier messages back as `message_history`. Saving them is your job.

**Offline testing** is a first-class feature. `TestModel` calls the tools with arguments generated from their schemas, as a smoke test. `FunctionModel` takes a function `(messages, info) -> ModelResponse`, which is the same idea as the book's `ScriptedModel`; the adapter here is 23 lines. `agent.override(model=...)` swaps the model inside a `with` block without touching the call site, and setting `models.ALLOW_MODEL_REQUESTS = False` makes any accidental real request fail.

- **Core abstraction:** a typed agent with injected dependencies.
- **Tools:** `@agent.tool` (with context) or `@agent.tool_plain`; schema from type hints, description from the docstring.
- **State:** message history returned by each run; you store it.
- **Offline testing:** `TestModel`, `FunctionModel`, `override`.

## Version 4: Google ADK

Google's Agent Development Kit splits the work in two. An `Agent` is a declaration: a name, a model, an instruction and tools. A **runner** is the object that executes it: it takes a user message, drives the agent's model and tool calls, saves what happens to a session, and yields a stream of events to the caller.

```python
def build_agent(world: HelplineWorld, before_model_callback: Callable[..., Any] | None = None,
                wrap: Callable[..., Any] = errors_as_results) -> Agent:
    return Agent(
        name="helpline",
        model="gemini-flash-latest",  # never called offline: the callback below answers first
        instruction=SYSTEM_PROMPT,
        tools=[wrap(fn) for fn in make_tools(world)],
        before_model_callback=before_model_callback,
    )


async def run_async(task: str, world: HelplineWorld, agent: Agent | None = None) -> Outcome:
    sessions = InMemorySessionService()
    await sessions.create_session(app_name="helpline", user_id="customer", session_id="s1")
    runner = Runner(agent=agent or build_agent(world, scripted_callback()), app_name="helpline", session_service=sessions)
    message = types.Content(role="user", parts=[types.Part(text=task)])
    outcome, failed = Outcome(), set()
    async for event in runner.run_async(user_id="customer", session_id="s1", new_message=message):
        for part in event.content.parts if event.content else []:
            ...  # collect function calls, error responses and the final text
```

The agent declaration is five lines; the ceremony is around it. A run needs a session service, a session created under an app name and user id, a `Content` object for the message, and an async loop over events. That is more code than the other versions, and it is the code a production service needs anyway: every conversation is keyed by app, user and session from the first line. The session service is where state lives. `InMemorySessionService` loses it on restart; the documentation lists database-backed and Vertex AI services with the same interface. Sessions also carry a key-value `state` that tools can read and write through a `ToolContext` parameter, with key prefixes that set the scope (`user:` for all of a user's sessions, `app:` for everyone, `temp:` for one invocation). The documented way to run an agent during development is the `adk run` command or the `adk web` browser interface, neither of which needs the runner code above.

Tools are plain functions. ADK's convention for failure is in the return value: return a dict with `"status": "error"` and an explanation. An exception is not caught, so the version wraps each tool:

```python
def errors_as_results(fn: Callable[..., Any]) -> Callable[..., Any]:
    """ADK tools report failure in the returned dict; an exception would end the run."""

    @functools.wraps(fn)  # keeps the name, docstring and signature ADK builds the schema from
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        try:
            return fn(*args, **kwargs)
        except ToolError as exc:
            return {"status": "error", "error": str(exc)}

    return wrapper
```

**Offline testing.** The ADK documentation has no page on a mock or test model (checked 1 December 2026); its testing material is about evaluation. What it does document is `before_model_callback`: a function that runs before each model call, and if it returns an `LlmResponse`, the model call is skipped and that response is used instead. This chapter uses it as the fake model. The agent keeps a Gemini model name that is never contacted, and no API key was set when the code ran. The callback adapter is 26 lines. It has one trap, which exercise 3 exposes: ADK's per-run cap on model calls (`max_llm_calls` in `RunConfig`) is counted after the callback has had its chance to answer, so a callback-based fake is never counted against it. The installed source also has an abstract `BaseLlm` class that a custom model could subclass; that route was not used here because it was not found in the documentation.

- **Core abstraction:** a declared agent executed by a runner over a session.
- **Tools:** plain functions; failures reported as a `status` in the returned dict.
- **State:** sessions and their `state`, held by a session service.
- **Offline testing:** `before_model_callback` returning a canned response.

## Version 5: Microsoft Agent Framework

Microsoft Agent Framework has SDKs for .NET, Python and Go; this is the Python one. Its core abstraction is an `Agent` wrapped around a chat client. The chat client is the provider connection and, less obviously, also where the tool-calling loop lives.

```python
def build_agent(client: Any, world: HelplineWorld, detailed_errors: bool = True) -> Agent:
    # By default a failed tool call reaches the model as "Error: Function failed."
    # with the reason withheld. Helpline's errors are written for the model, so pass them on.
    client.function_invocation_configuration["include_detailed_errors"] = detailed_errors
    client.function_invocation_configuration["max_iterations"] = 10
    return Agent(client=client, name="helpline", instructions=SYSTEM_PROMPT, tools=make_tools(world))


async def run_async(task: str, world: HelplineWorld, agent: Agent | None = None) -> Outcome:
    agent = agent or build_agent(ScriptedChatClient(), world)
    response = await agent.run(task)
    contents = [c for m in response.messages for c in m.contents]
    failed = {c.call_id for c in contents if c.type == "function_result" and c.exception}
    calls = [(c.name, c.parse_arguments(), c.call_id in failed) for c in contents if c.type == "function_call"]
    return Outcome(calls=calls, final=response.text)
```

This is the shortest agent of the four: construct, `await agent.run(task)`, read `response.text`. The plain functions from `make_tools` go straight into `tools=`. The response carries every message of the run, including function calls and results, so the trajectory is easy to read back.

State across turns is an `AgentSession`: `session = agent.create_session()`, then `agent.run(..., session=session)` on each turn. A session can be serialised with `to_dict()` and restored, and with some providers the history is kept on the provider's side and the session holds only an id.

The framework's default for tool errors is cautious. A raised exception is caught, the model is told only `Error: Function failed.`, and the real message is kept on the result object for your code. The documentation's reason is that exception text can contain sensitive data. For Helpline, whose `ToolError` messages are written to be read by the model, `include_detailed_errors` is switched on.

**Offline testing.** There is no ready-made fake, but the repository has an official sample of a custom chat client, and the pattern is small: subclass `BaseChatClient`, implement `_inner_get_response`, and mix in `FunctionInvocationLayer` so the client gets the tool loop.

```python
class ScriptedChatClient(FunctionInvocationLayer, BaseChatClient):
    """A chat client with the framework's tool-calling loop on top of a scripted model."""
```

Leave the layer out and the run ends after the model's first reply, with the tool call returned unexecuted and no text (checked by running it). The adapter is 29 lines.

- **Core abstraction:** an agent over a layered chat client.
- **Tools:** plain typed functions, or `@tool` for explicit names and schemas.
- **State:** `AgentSession`, stored locally or by the provider.
- **Offline testing:** a custom chat client.

## What the comparison showed

### Same behaviour, different amounts of code

`ch09/compare.py` runs all five versions on the three scenarios, checks each `Outcome` against the own-loop baseline, and counts lines of code (no blanks, comments, imports or docstrings), split into the agent part and the offline model adapter.

```text
$ python -m ch09.compare
version                    package version   agent lines  fake-model lines   same result as own loop
own loop (agentkit)        -                           7                 0   3/3 scenarios
LangGraph                  1.2.25                     25                25   3/3 scenarios
Pydantic AI                2.77.0                     25                23   3/3 scenarios
Google ADK                 2.15.1                     36                26   3/3 scenarios
Microsoft Agent Framework  1.26.0                     13                29   3/3 scenarios
```

Read the numbers with three cautions. They are for one small agent as this book wrote it, each count includes the code that turns the framework's history into an `Outcome`, and the own loop's 7 lines rest on a 201-line file that the team maintains itself. With those said, the table supports two plain conclusions. All five produce identical behaviour: same tool calls, same arguments, same final text, same refunds and escalations. And the agent itself is 13 to 36 lines in every framework. For an agent this size, no framework saves a meaningful amount of code over the loop you already have. What differs is what else comes with it.

The test suite makes the same point from the other side. `ch09/test_versions.py` has three tests that assert on the shop's state, and a pytest fixture runs them against every version:

```text
$ python -m pytest ch09 -q
...............                                                          [100%]
15 passed in 0.97s
```

Tests written against the world, and not against a framework's message classes, survive a change of framework.

### When a tool raises

The agent files each contain a few lines whose only job is to get a tool's error message back to the model. `ch09/tool_errors.py` removes those lines and runs the third scenario with each framework's defaults.

```text
$ python -m ch09.tool_errors
LangGraph ToolNode         run raised ToolError: '1007' is not an order id; ids look like A-1234
Pydantic AI                run raised ToolError: '1007' is not an order id; ids look like A-1234
Google ADK                 run raised ToolError: '1007' is not an order id; ids look like A-1234
Microsoft Agent Framework  run finished; the model was told: 'Error: Function failed.'; escalations: []
```

In three of the four, an ordinary exception in a tool ends the whole run. That is a defensible default (an unexpected exception is a bug, and bugs should be loud), but it is the opposite of chapter 2's rule that every failure becomes text the model can read. In the fourth, the run survives but the model learns nothing it can act on, so the scripted model gives up and the $329 case is never escalated. Each framework has its own way to say "this failure is for the model": `handle_tool_errors` on `ToolNode`, raising `ModelRetry` in Pydantic AI, a `status` field in ADK, `include_detailed_errors` in Agent Framework. A customer mistyping an order id is the most ordinary event in support. With the defaults, it would have crashed three of these agents on their first day.

### What the model was sent

`ch09/model_view.py` records the request that reached the scripted model in each version. Trimmed to the lines that differ:

```text
$ python -m ch09.model_view
--- own_loop
  system prompt: unchanged
  lookup_order schema: {"properties": {"order_id": {"type": "string"}}, "required": ["order_id"], "type": "object"}
--- with_pydantic_ai
  system prompt: unchanged
  lookup_order schema: {"additionalProperties": false, "properties": {"order_id": {"type": "string"}}, "required": ["order_id"], "type": "object"}
--- with_adk
  system prompt: ours plus 'You are an agent. Your internal name is "helpline".'
  lookup_order schema: {"properties": {"order_id": {"title": "Order Id", "type": "string"}}, "required": ["order_id"], "title": "lookup_orderParams", "type": "object"}
--- with_agent_framework
  system prompt: unchanged
  lookup_order schema: {"properties": {"order_id": {"title": "Order Id", "type": "string"}}, "required": ["order_id"], "title": "lookup_order_input", "type": "object"}
  after the bad id, the adapter saw: "Error: Function failed. Exception: '1007' is not an order id; ids look like A-1234"
```

LangGraph's request matched the own loop's and is omitted. ADK added a sentence to the system prompt. Pydantic AI added `additionalProperties: false` to the schema; two others added `title` fields. Agent Framework wrapped the error text. These are small, and a capable model will not be thrown by any of them. They are shown because this is what "abstraction over the prompt" means in practice: the request is assembled by code you did not write, and it differs from what you would have sent. One caveat on the method: this is the request as each framework handed it to a custom model object. A real provider adapter inside the framework may reshape it again, so in production, log the request at the provider boundary.

### The table

Everything in this table was observed in the code above or read in the documentation cited in the tool walkthrough.

| | Own loop | LangGraph 1.2 | Pydantic AI 2.77 | Google ADK 2.15 | MS Agent Framework 1.26 |
|---|---|---|---|---|---|
| Core abstraction | A function and a run record | State graph: nodes and edges | Typed agent with injected dependencies | Declared agent, run by a runner over a session | Agent over a layered chat client |
| Who writes the loop | You, once | You, as graph wiring (or a prebuilt agent) | The framework | The framework | The framework (in the chat client) |
| Tool declaration | `@tool` on a typed function | Typed functions to `bind_tools` and `ToolNode` | `@agent.tool` with `RunContext`, or plain functions | Plain functions | Plain functions, or `@tool` |
| A tool raises (default) | Error text to the model | Run fails | Run fails | Run fails | Model told "Function failed", detail withheld |
| How to return the error | Built in | `handle_tool_errors=` | Raise `ModelRetry` | Return `{"status": "error"}` | `include_detailed_errors` |
| State across turns | Your message list | Graph state; checkpointer per thread | Message history you pass back | Session service and session state | `AgentSession` |
| Offline model | `ScriptedModel` | Fake chat model (`GenericFakeChatModel` or a subclass) | `TestModel`, `FunctionModel`, `override` | `before_model_callback` (no test model documented) | Custom `BaseChatClient` (official sample) |
| Fake-model adapter here | 0 lines | 25 | 23 | 26 | 29 |
| Agent code here | 7 lines + 201-line `agentkit` | 25 | 25 | 36 | 13 |
| Loop limit used | `max_steps` | `recursion_limit` | `UsageLimits(request_limit=)` | `RunConfig(max_llm_calls=)` | `max_iterations` |
| Sync or async entry | Sync | Both | Both | Async (sync wrapper for local testing) | Async |
| Added to the request | Nothing | Nothing observed | `additionalProperties: false` | A sentence in the system prompt; schema titles | Schema titles |

The table says nothing about which framework is most widely used. This chapter has no sourced adoption data, and download counts are a poor proxy for fit.

## Two more you will hear about

**Mastra** is a TypeScript framework, and the main reason to look at it is that your product is TypeScript end to end. Its documentation (mastra.ai/docs, checked 2 December 2026) describes agents created with `new Agent({...})` taking instructions, a model given as a `provider/model` string, and tools; tools created with `createTool()` with a Zod `inputSchema` (Zod is the TypeScript counterpart of Pydantic) and an `execute` function; and, alongside agents, workflows with typed steps, branching and suspend-and-resume, memory, MCP connections, evals and tracing, with a local Studio interface for trying agents out. It was not run for this book. The concepts map one-to-one onto this chapter: a typed tool, an agent object that owns the loop, and a storage adapter for state.

**CrewAI** is a Python framework organised around teams of agents. Its documentation (docs.crewai.com, checked 2 December 2026) defines an agent by a `role`, a `goal` and a `backstory`, plus optional tools and a model; a crew is a set of such agents given tasks and run under a process, sequential by default or hierarchical with a manager model. A second layer, Flows, is described as event-driven workflows that hold state and control flow, inside which crews are called. It was not run for this book. The design choice to notice is that the role, goal and backstory are assembled into prompts by the framework, which makes a multi-agent prototype quick to write and puts more distance between you and the text the model receives. Chapter 11 discusses when a team of agents is the right design at all; settle that before choosing a framework built around it.

## How to choose

Start from what you need that the loop does not give you, and pick the framework whose core abstraction is that thing.

- **You need explicit, inspectable control flow** (fixed steps mixed with agent steps, pauses for approval, resuming from a checkpoint): a graph framework such as LangGraph. You accept writing the wiring and taking on the LangChain message and model classes.
- **You need typed inputs and outputs and easy unit tests** in a Python service: Pydantic AI. Dependency injection fits request-scoped services, and it had the best offline testing story of the four.
- **You are deploying on a particular cloud** and want its hosting, session storage and developer tooling: that vendor's kit. ADK's session services and development UI, and Agent Framework's provider-side sessions and .NET, Python and Go SDKs, are the reasons to choose them; the plain agent loop is not.
- **You need none of that yet:** keep your own loop. It is the easiest version to debug and the only one with no upgrade schedule but your own.

Then weigh the team. Priya's question was about three new hires. A framework gives them documentation, examples and a vocabulary on day one. A home-grown loop gives them 200 lines they can read in an afternoon, and then every feature after that is theirs to build. Both are reasonable. The wrong reasons to choose are that a framework is fashionable, or that adopting one feels like progress.

Whichever you choose, run this chapter's three checks on it before committing: what happens when a tool raises, what the request to the model contains, and how you fake the model in a test. Each took under 70 lines here and each found something.

## Keeping your code portable

**Portability** is being able to move your agent to a different framework, or back to your own loop, without rewriting the parts that carry the product's behaviour. This chapter got it almost for free, and the structure is worth copying:

- **Tools are plain typed functions with docstrings**, in a module that imports no framework. Each framework file adapts them in one line or one small wrapper. Business rules and error messages live in the function, where every framework gets them.
- **Prompts are plain strings** in your own module, not framework template objects.
- **Errors are your own exception type**, translated at the edge (`ModelRetry`, a status dict, an error handler) in one place per framework.
- **Tests assert on outcomes in your domain** (what was refunded, what was escalated), through one small function per framework that runs a task.
- **The framework is confined to one file.** Exercise 4 turns that into a test that fails if a framework import appears in the portable core.

```text
$ python -m ch09.solutions.ex4_portability_check
helpline_case.py           -
own_loop.py                -
tool_errors.py             langchain_core, langgraph, pydantic_ai
with_adk.py                google
with_agent_framework.py    agent_framework
with_langgraph.py          langchain_core, langgraph
with_pydantic_ai.py        pydantic_ai
helpline.py                -
ok: the portable core imports no framework
```

(Three lines for other files with no framework imports are trimmed.) What does not port is state. A LangGraph checkpoint, an ADK session and an Agent Framework session are different formats, so if conversations must outlive a migration, keep your own copy of the message history in a neutral shape, or plan a cut-over.

### Case outcome

Helpline's team spent two days on the five versions. The decision was to keep the portable core exactly as it is, move the conversational agent to a framework with typed dependencies and a built-in test model because the new hires would write most of the tests, and note that the refund approval flow planned for chapter 12 points towards a graph. What Priya took to the hiring meeting was the tool-error probe and the three-test suite. The first showed that every option needed care on day one. The second meant the choice could be revisited in a year, with the tests still passing.

## Tool walkthrough: four frameworks in one environment

This chapter is the tool walkthrough, so this section records what was run and what it was checked against.

All four frameworks were installed together in one Python 3.11 virtual environment with `pip install -r ch09/requirements.txt` and did not conflict. Every script in `code/ch09/` was executed offline, with no provider API key set. Versions: `langgraph` 1.2.25 with `langchain-core` 1.8.5, `pydantic-ai-slim` 2.77.0, `google-adk` 2.15.1, `agent-framework-core` 1.26.0.

Documentation read before writing the code, on 1 and 2 December 2026:

- LangGraph: `docs.langchain.com/oss/python/langgraph/quickstart`, `/graph-api`, `/test` and `/workflows-agents` (ToolNode); `docs.langchain.com/oss/python/langchain/test/unit-testing` (fake chat models). The `handle_tool_errors` option was taken from the `ToolNode` reference docstring in the installed package.
- Pydantic AI: `pydantic.dev/docs/ai/guides/testing/`, `/tools-toolsets/tools/` and `/core-concepts/agent/`.
- Google ADK: `adk.dev/get-started/python/`, `/tools-custom/function-tools/`, `/callbacks/types-of-callbacks/`, `/sessions/state/`, `/runtime/runconfig/` and `/agents/models/`.
- Microsoft Agent Framework: `learn.microsoft.com/en-us/agent-framework/agents/tools/function-tools`, `/concepts/agents/`, `/concepts/agents/custom-agents` and `/concepts/agents/conversations/`; the official sample `python/samples/02-agents/chat_client/custom_chat_client.py` in the `microsoft/agent-framework` repository.
- Mastra and CrewAI: documentation only, as cited above; no code was written or run.

Relative to the plain-Python version, each framework replaces `run_agent` and `@tool`, and adds persistence, streaming and integrations that this chapter did not exercise. Two things were observed that the documentation pages read did not state: ADK's addition to the system prompt, and the interaction between `before_model_callback` and `max_llm_calls`. Both come from running version 2.15.1 and may change. Two runtime details are worth knowing before you run the code: Pydantic AI 2.77 prints a start-up banner unless `PYDANTIC_AI_NO_BANNER=1` is set (the version file sets it), and Agent Framework logs two warning lines to the terminal when the tool call in scenario three fails.

Other options in the same space include the OpenAI Agents SDK (chapter 11) and the Claude Agent SDK (chapter 15).

## Common mistakes

- **Choosing by reputation.** Build your smallest real agent in the two candidates and compare the code. It takes a day or two and replaces opinion with evidence.
- **Never looking at the request.** Log what is sent to the model at least once per framework upgrade. Prompts and schemas are assembled for you and can change between versions.
- **Trusting the default for tool errors.** Three of four frameworks here ended the run on an ordinary exception. Decide which failures are for the model and wire that explicitly, then test it with a bad argument.
- **Letting framework types spread.** Once tools take a framework's context object and prompts are its templates, leaving costs a rewrite. Keep the framework at the edge.
- **Testing only with a real model.** Every framework here could be run with a fake model in under 30 lines. Without one your tests are slow, cost money and fail at random.
- **Assuming a fake exercises everything.** A fake that short-circuits the model can also bypass limits and middleware, as the ADK callback did with `max_llm_calls`. Know what your fake skips.
- **Not pinning versions.** An unpinned agent framework will break on a routine install. Pin exact versions and upgrade on purpose.
- **Adopting a framework to avoid understanding the loop.** The loop is 25 lines. When a framework run goes wrong, that understanding is what you debug with.

## Summary

A framework gives you the loop, tool plumbing, state, streaming, tracing hooks and integrations, and costs you distance from the prompt, upgrade churn and deeper stack traces. The same Helpline agent built five ways behaved identically and took 13 to 36 lines in each framework, so the choice is not about code volume. It is about the core abstraction (a graph, a typed agent with dependencies, a runner over sessions, an agent over a chat client), about defaults such as what happens when a tool raises, and about how easily you can test offline. Check those three things yourself before committing. Keep tools, prompts, errors and tests in plain Python that imports no framework, and the decision stays reversible.

## Terms introduced

- **orchestration framework**: a library that owns the agent loop and its plumbing (tool schemas, state, streaming, tracing hooks), so you supply tools, instructions and control flow.
- **graph (agent framework)**: a description of an agent or workflow as steps and the allowed transitions between them.
- **node**: one step in a graph, written as a function that reads the current state and returns an update to it.
- **edge**: a rule saying which node runs after another; a conditional edge chooses the next node by inspecting the state.
- **state graph**: a graph whose nodes all read and write one shared, typed state object, which can be saved between steps.
- **dependency injection (agent framework)**: declaring what tools need at run time (a database, the current user) as a typed object that is passed in per run and handed to each tool, instead of being global.
- **runner**: the object that executes a declared agent: it takes a message, drives model and tool calls, saves events to a session and returns results.
- **portability**: being able to move an agent to another framework without rewriting its tools, prompts, error messages and tests.

## Interview questions

**1. What does an agent framework give you that a hand-written loop does not, and what does it cost?**

It gives you the loop, tool schema generation and validation, state persistence, streaming, tracing hooks and provider integrations, already written and documented. It costs you direct control of the request the model sees, exposure to frequent breaking changes, and harder debugging because failures surface through the framework's layers. For a small agent the code saving is negligible; the gain is in the surrounding features and in onboarding.

**2. How would you evaluate two frameworks for your team?**

Build the smallest agent that has the product's real shape in both, driven by the same scenarios and the same outcome-level tests. Then check three things: what happens when a tool raises, what request is actually sent to the model, and how the model is faked in a unit test. Compare the code and those findings, alongside what the team needs beyond the loop, such as resumable state or a particular cloud's hosting.

**3. Explain how LangGraph represents an agent.**

As a state graph. Nodes are functions that read a shared typed state and return updates; edges, some of them conditional, decide which node runs next. A tool-using agent is a model node and a tools node with a conditional edge that loops until the model stops requesting tools. Because state is explicit, a checkpointer can save it after each step, which is what makes pausing and resuming possible.

**4. What is dependency injection in an agent framework and why is it useful?**

The agent declares the type of a run-time dependency, such as a database handle or the authenticated user, and each run supplies an instance that every tool receives through a context parameter hidden from the model. One agent definition can then serve all requests without globals, tools are easy to test with a fake dependency, and a type checker can verify their use.

**5. A tool raises an exception mid-run. What should happen, and what do frameworks do by default?**

Failures the model can fix, such as a malformed id, should come back as a tool result that says what was wrong and what to do. Genuine bugs should be logged and usually stop the run. Defaults vary: in this chapter's tests three frameworks ended the run and one returned a generic failure with the detail withheld. So you must find the framework's mechanism for recoverable errors and use it deliberately.

**6. How do you unit-test an agent built on a framework without calling a model?**

Use the framework's fake model if it has one, or the extension point for custom models: a fake chat model in LangChain, `TestModel` or `FunctionModel` in Pydantic AI, a model callback in ADK, a custom chat client in Agent Framework. Script the tool calls, run the agent against an in-memory copy of your system, and assert on the resulting state, not on the framework's message objects. Be aware of what the fake bypasses.

**7. How do you avoid being locked in to a framework?**

Keep tools as plain typed functions, prompts as plain strings and errors as your own exception type, in modules that import no framework, and confine the framework to a thin adapter. Write tests against domain outcomes. Keep your own record of conversation history if it must survive a migration, since persisted state formats do not transfer.

**8. When would you not use a framework at all?**

When the agent is a single loop with a few tools, the team understands that loop, and nothing yet requires resumable state, complex control flow or a platform's hosting. Your own loop is the easiest to debug and has no external upgrade schedule. Revisit the decision when a requirement appears that a framework's core abstraction solves directly.

## Exercises

Solutions are in `code/ch09/solutions/`. Install the frameworks first with `pip install -r ch09/requirements.txt` in a virtual environment.

1. **A fourth scenario.** Add a return that is outside the 30-day window (order A-1006, headphones, delivered 43 days ago) and run it on all five versions. Assert that each looks the order up, declines, and changes nothing in the shop. Solution: `ex1_fourth_scenario.py`.
2. **The frameworks' own fakes.** Write one test for the LangGraph version using `GenericFakeChatModel` with a replayed script, and one for the Pydantic AI version using `TestModel`. Explain in a comment what the `TestModel` test does and does not prove. Solution: `ex2_builtin_fakes.py` (run with pytest).
3. **A runaway loop.** Script a model that calls `lookup_order` for ever (set `helpline_case.active_policy`), and find the setting that stops it in each version. Record whether the run returns or raises, and after how many model calls. One of the five limits will not fire with this chapter's fake model; work out why. Solution: `ex3_runaway_loop.py`.
4. **A portability check.** Write a test that parses the imports of `helpline_case.py` and `worlds/helpline.py` and fails if either imports a framework. Solution: `ex4_portability_check.py`.
