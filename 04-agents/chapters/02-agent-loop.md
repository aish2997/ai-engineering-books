# Chapter 2: The agent loop from scratch in plain Python

**What you will learn**

- Why a model API is stateless, and what that means for the message list you keep and resend.
- What a tool specification is, and the round trip in which the model asks for a tool, your code runs it and the result goes back.
- How to write the agent loop, and the three ways a naive loop breaks.
- How to turn tool failures into results the model can read, and why every tool call must get a result.
- The stop conditions a loop needs: final answer, step limit, token budget and wall-clock limit.
- How to record a run and unit-test an agent with a scripted model, and what changes when the model is live.

Chapter 1 used `run_agent` as a black box. This chapter builds it. By the end you will have written every line of `code/agentkit/core.py`, the 200-line file the rest of the book imports, and you will know why each line is there. Frameworks (chapter 9) wrap this same loop; when one misbehaves, the engineer who has written the loop by hand is the one who can debug it.

The chapter goes in four steps: one round trip by hand, the loop, error handling, and the record of a run. The intermediate versions are in `code/ch02/`. All of it runs offline from the `code/` folder against a scripted model, a stand-in whose replies are programmed in Python, so the output below is exactly what you will see. A real model would phrase things differently and would not always take the same steps; the last sections cover what that changes.

## The API is stateless

Chapter 1 defined an LLM as text in, text out, with no memory between calls. Here is that property causing a bug. From `ch02/step1_round_trip.py`:

```python
first = model.chat([user("My order number is A-1002.")])
second = model.chat([user("Where is it?")])
```

```text
1. Two separate calls. The second knows nothing of the first.
  reply 1: Thanks. What would you like to know about order A-1002?
  reply 2: Which order do you mean? I need an order number; it looks like A-1234.
```

The second call is a new request to a server that kept nothing from the first. A **stateless API** is one where each request must carry everything needed to answer it. Model APIs work this way: there is no session on the provider's side that your next call continues. (Some providers offer optional features that store a conversation for you. They are a convenience on top; the model itself still sees only what is in the request.)

So the conversation lives in your program. You keep a list, append to it and send the whole list every time:

```python
messages = [user("My order number is A-1002."), assistant(first), user("Where is it?")]
reply = model.chat(messages, tools=[LOOKUP_ORDER_SPEC])
```

Two consequences run through the rest of the book. First, you control exactly what the model knows, because you build the list: you can edit it, shorten it or replay it. Second, you pay for the whole list on every call. A conversation's tenth call sends the first nine exchanges again as input tokens.

## Messages and roles

A **message** is one entry in that list. Each has a **role** saying who it is from, and content. This book uses three roles, as plain dicts:

```python
{"role": "user", "content": "Where is my order?"}
{"role": "assistant", "content": "Let me check.", "tool_calls": [ToolCall(...)]}
{"role": "tool", "tool_call_id": "call_1", "name": "lookup_order", "content": "{...}"}
```

- `user`: what the person (or the calling program) said.
- `assistant`: what the model replied. It can hold text, tool calls, or both.
- `tool`: the output of one tool call, sent by your code.

The system prompt is passed separately as `system=`. Providers differ in the details: Anthropic puts tool output inside a `user` message, OpenAI uses typed items instead of a `tool` role. `common/llm.py` converts the book's dicts to the provider's shape, and the walkthrough at the end of this chapter shows a second provider's version. The three helpers `user(text)`, `assistant(reply)` and `tool_result(call, content)` build the dicts.

## A tool specification

Before the model can ask for a tool, it has to be told the tool exists. A **tool specification** is the description you send with the request. It has three parts:

```python
LOOKUP_ORDER_SPEC = {
    "name": "lookup_order",
    "description": "Get one order: items, status, delivery date, address and total. Order ids look like A-1234.",
    "input_schema": {
        "type": "object",
        "properties": {"order_id": {"type": "string"}},
        "required": ["order_id"],
    },
}
```

The `name` is what the model writes when it asks for the tool. The `description` is the only documentation the model gets: it decides from this text whether and when to use the tool. The `input_schema` describes the arguments in **JSON Schema**, a standard format for describing the shape of JSON data: which properties exist, their types and which are required. The model reads the schema to form its arguments, and you can use the same schema to check them.

The specification is part of the prompt. It costs input tokens on every call, and its wording changes the model's behaviour as much as the system prompt does. Chapter 3 is about writing it well.

## One round trip by hand

With the conversation and the specification in place, the model's reply to "Where is it?" is not text:

```text
2. Resend the conversation, and offer a tool.
  text: ''  stop_reason: tool_use
  tool call: name=lookup_order args={'order_id': 'A-1002'} id=call_1
```

The reply holds a tool call: the tool's name, the arguments and an `id`. It also has a **stop reason**, the field in which the API says why the model stopped writing. `tool_use` means it stopped to wait for a tool; `end_turn` means it finished its answer; `max_tokens` means it hit the output limit mid-sentence; `refusal` means it declined.

Nothing has happened to any order yet. Your code now does three things: run the function, append the model's turn to the list, and append the output as a **tool result**, the message that carries one tool call's output back to the model, tagged with that call's id:

```python
result = world.lookup_order(**tc.args)
messages.append(assistant(reply))
messages.append(tool_result(tc, json.dumps(result)))
final = model.chat(messages, tools=[LOOKUP_ORDER_SPEC])
```

```text
3. Run the tool yourself and send the result back.
  text: Order A-1002 (USB-C hub) has shipped and is on its way to 8 Kings Road, Austin, TX. You can follow it under Account > Orders.
  stop_reason: end_turn

4. The conversation after one round trip:
  user      'My order number is A-1002.'
  assistant 'Thanks. What would you like to know about order A-1002?'
  user      'Where is it?'
  assistant ''  tool_calls=[lookup_order({'order_id': 'A-1002'}) id=call_1]
  tool      for call_1: {"id": "A-1002", "customer": "maya@example.com", "status": "...
  assistant 'Order A-1002 (USB-C hub) has shipped and is on its way to 8 Kings Road, Austin, TX. You can follow it under Account > Orders.'

  input tokens per call: [7, 3, 84, 158]
```

That is the whole mechanism: the model asks, you run, you return the result, the model continues. One question took two model calls. The input token counts (estimates, from the scripted model) show the resend: the call with the tool specification costs 84 tokens, and the next costs 158 because it carries the same content plus the tool call and its result.

The `id` earns its place when the model asks for several tools in one reply. Each result names the call it answers, so the model can match them up.

## Tools as Python functions

Writing a specification by hand for each function is tedious, and the copy drifts from the code. A typed Python function already contains the same information: its name, its docstring and its parameter types. Step 2 adds two pieces to generate the specification from the function. These are final; they are the code in `agentkit/core.py`.

A `Tool` pairs the function with what the model sees:

```python
@dataclass
class Tool:
    name: str
    description: str
    input_schema: dict[str, Any]
    fn: Callable[..., Any]

    def spec(self) -> ToolSpec:
        """The part of the tool the model sees."""
        return {"name": self.name, "description": self.description, "input_schema": self.input_schema}
```

The `@tool` decorator builds one from a function's signature:

```python
_JSON_TYPES: dict[Any, str] = {str: "string", int: "integer", float: "number", bool: "boolean", list: "array", dict: "object"}


def _json_type(annotation: Any) -> dict[str, Any]:
    origin = typing.get_origin(annotation)
    if origin in (typing.Union, types.UnionType):  # Optional[X] / X | None
        inner = [a for a in typing.get_args(annotation) if a is not type(None)]
        return _json_type(inner[0]) if inner else {}
    if origin is typing.Literal:
        return {"type": "string", "enum": list(typing.get_args(annotation))}
    if origin in (list, dict):
        return {"type": _JSON_TYPES[origin]}
    return {"type": _JSON_TYPES[annotation]} if annotation in _JSON_TYPES else {}


def tool(fn: Callable[..., Any] | None = None, *, name: str | None = None, description: str | None = None) -> Any:
    """Turn a typed function into a `Tool`.

    The tool's name is the function name, its description is the docstring,
    and its input schema comes from the type hints. Parameters with a default
    value are optional.
    """

    def build(f: Callable[..., Any]) -> Tool:
        hints = typing.get_type_hints(f)
        properties: dict[str, Any] = {}
        required: list[str] = []
        for pname, param in inspect.signature(f).parameters.items():
            properties[pname] = _json_type(hints.get(pname, str))
            if param.default is inspect.Parameter.empty:
                required.append(pname)
        schema = {"type": "object", "properties": properties, "required": required}
        return Tool(name or f.__name__, description or inspect.getdoc(f) or "", schema, f)

    return build(fn) if fn is not None else build
```

`str` becomes `"string"`, a `Literal["a", "b"]` becomes an enum, a parameter with a default is left out of `required`. Used on a function, it produces the same specification as the hand-written one:

```python
@tool
def lookup_order(order_id: str) -> dict:
    """Get one order: items, status, delivery date, address and total. Order ids look like A-1234."""
    return world.lookup_order(order_id)
```

```text
$ python -m ch02.step2_loop
spec: {
  "name": "lookup_order",
  "description": "Get one order: items, status, delivery date, address and total. Order ids look like A-1234.",
  "input_schema": {
    "type": "object",
    "properties": {
      "order_id": {
        "type": "string"
      }
    },
    "required": [
      "order_id"
    ]
  }
}
```

This is deliberately small. It does not describe individual parameters or validate types. Chapter 3 replaces the schema generation with Pydantic models where that matters.

## The loop, first version

One round trip answered one question. A task that needs several tools needs the round trip repeated until the model stops asking. That repeat is the agent loop:

```python
def run_agent_v1(model: Model, tools: Sequence[Tool], task: str, system: str = "") -> str:
    """The loop, with nothing to protect it."""
    by_name = {t.name: t for t in tools}
    specs = [t.spec() for t in tools]
    messages: list[Message] = [user(task)]
    while True:
        reply = model.chat(messages, system=system, tools=specs)
        messages.append(assistant(reply))
        if not reply.tool_calls:
            return reply.text
        for tc in reply.tool_calls:
            result = by_name[tc.name].fn(**tc.args)
            messages.append(tool_result(tc, json.dumps(result)))
```

Each pass calls the model with everything so far. If the reply has no tool calls, the text is the final answer and the loop ends: the model decides when the task is done. Otherwise each tool call is run and its result appended, and the loop goes round again.

With a model that behaves, this works. `step2_loop.py` then runs it against three scripted models, each with one flaw that real models show:

```text
well-behaved model:
  Order A-1002 (USB-C hub) has shipped and is on its way to 8 Kings Road, Austin, TX.

bad_argument:
  crashed with ToolError: '1002' is not an order id; ids look like A-1234

invented_tool:
  crashed with KeyError: 'track_shipment'

never_satisfied:
  crashed with RuntimeError: stopped by hand after 50 model calls
```

1. **A bad argument.** The model dropped the `A-` prefix. The tool raised, the exception went up through the loop, and the run died. The customer gets a 500 error because of a typo the model could have fixed.
2. **An invented tool.** The model asked for `track_shipment`, which does not exist. Models do this, especially when a tool with that name would be reasonable. The dictionary lookup raised `KeyError`.
3. **No end.** The model kept asking for the same lookup. Nothing in the loop limits it, so it ran until the script stopped it by hand at 50 calls. With a real model this is a loop that spends money until someone notices.

The next two sections fix these.

## Errors are results the model can read

In ordinary code an exception means stop: something is wrong and a programmer must look. In an agent loop most tool failures are not that. A wrong order id, a missing argument and a timeout are all situations the model can respond to, if it finds out. The fix is to catch every failure and send it back as the tool's result.

Step 3 adds `execute`, which runs one tool call and never raises. This is the final code:

```python
def _check_args(t: Tool, args: dict[str, Any]) -> str | None:
    """Return a problem with `args`, or None. Only the cheap checks."""
    props = t.input_schema.get("properties", {})
    missing = [p for p in t.input_schema.get("required", []) if p not in args]
    if missing:
        return f"missing required argument(s): {', '.join(missing)}"
    unknown = [a for a in args if a not in props]
    if unknown:
        return f"unknown argument(s): {', '.join(unknown)}; expected {', '.join(props) or 'none'}"
    return None


def execute(tools: dict[str, Tool], tc: ToolCall) -> tuple[str, bool]:
    """Run one tool call. Returns (result text, is_error).

    Nothing a tool does can crash the loop: every failure becomes text the
    model reads on its next turn.
    """
    t = tools.get(tc.name)
    if t is None:
        return f"error: unknown tool {tc.name!r}; available: {', '.join(tools)}", True
    problem = _check_args(t, tc.args)
    if problem:
        return f"error: {problem}", True
    try:
        result = t.fn(**tc.args)
    except ToolError as exc:
        return f"error: {exc}", True
    except Exception as exc:  # a bug or outage in the tool, not the model's fault
        return f"error: {type(exc).__name__}: {exc}", True
    return (result if isinstance(result, str) else json.dumps(result, default=str)), False
```

There are four kinds of failure here, and each produces a message written for the model. An unknown tool gets the list of tools that do exist. Missing or unexpected arguments are named. A `ToolError` is the exception a tool author raises on purpose, with a message meant for the model: `'1002' is not an order id; ids look like A-1234` says what was wrong and what a right value looks like. Anything else is a bug or an outage, reported by type and message. The second return value marks the result as an error; providers accept that flag on a tool result, and it helps the model to treat the text as a failure and not as data.

The second rule this step enforces: **every tool call must get a result.** When an assistant message contains tool calls, the next request must contain a result for each one, matched by id. Provider APIs reject a conversation with an unanswered call, and a model that sees a call with no result has no way to know what happened. The rule holds when the tool fails (the error is the result), when the tool does not exist, and when your code decides not to run the call at all.

That last case appears as soon as the loop has a limit. A **stop condition** is a rule that ends the loop. The first version had one, the final answer, and it was in the model's hands. The **step limit** is the first one in yours: a cap on the number of tool calls in a run. Here is the loop with both fixes, from `ch02/step3_errors.py`:

```python
        for tc in reply.tool_calls:
            if steps >= max_steps:
                # Every tool call must get a result, even when we stop.
                messages.append(tool_result(tc, "error: step limit reached, call not run", is_error=True))
                continue
            result, is_error = execute(by_name, tc)
            steps += 1
            messages.append(tool_result(tc, result, is_error))
        if steps >= max_steps:
            return "", "max_steps", messages
```

The same three flawed models, through the new loop:

```text
$ python -m ch02.step3_errors
bad_argument (max_steps=10):
    model asks   call_1: lookup_order({"order_id": "1002"})
    error        call_1: error: '1002' is not an order id; ids look like A-1234
    model asks   call_2: lookup_order({"order_id": "A-1002"})
    result       call_2: {"id": "A-1002", "customer": "maya@example.com", "status": "shipped", ...
    stop: final   final: Order A-1002 (USB-C hub) has shipped and is on its way to 8 Kings Road, Austin, TX.

invented_tool (max_steps=10):
    model asks   call_1: track_shipment({"order_id": "A-1002"})
    error        call_1: error: unknown tool 'track_shipment'; available: lookup_order, get_pol...
    model asks   call_2: lookup_order({"order_id": "A-1002"})
    result       call_2: {"id": "A-1002", "customer": "maya@example.com", "status": "shipped", ...
    stop: final   final: Order A-1002 (USB-C hub) has shipped and is on its way to 8 Kings Road, Austin, TX.

never_satisfied (max_steps=5):
    model asks   call_1: lookup_order({"order_id": "A-1002"})
    model asks   call_2: get_policy({"topic": "shipping"})
    result       call_1: {"id": "A-1002", "customer": "maya@example.com", "status": "shipped", ...
    result       call_2: Standard shipping takes 3-5 business days and costs $4.99, free on ord...
    model asks   call_3: lookup_order({"order_id": "A-1002"})
    model asks   call_4: get_policy({"topic": "shipping"})
    result       call_3: {"id": "A-1002", "customer": "maya@example.com", "status": "shipped", ...
    result       call_4: Standard shipping takes 3-5 business days and costs $4.99, free on ord...
    model asks   call_5: lookup_order({"order_id": "A-1002"})
    model asks   call_6: get_policy({"topic": "shipping"})
    result       call_5: {"id": "A-1002", "customer": "maya@example.com", "status": "shipped", ...
    error        call_6: error: step limit reached, call not run
    stop: max_steps   final: (none)
```

The first two runs recover: the model reads the error, corrects itself and answers. Each recovery cost one extra model call, which is far cheaper than a failed conversation. The third run stops at five steps. The limit fell in the middle of a turn that asked for two tools, so `call_5` ran and `call_6` did not, and `call_6` still got a result saying so. The conversation is left in a valid state: it could be handed to a person, or continued later with a higher limit.

A run that stops on a limit has no final answer. Your application has to decide what the user sees then: an apology and a handover is usual. Do not present the last thing the model happened to say as if it were the answer.

## Recording the run

The loop so far returns text. In production that is not enough. When a customer complains that Helpline refunded the wrong amount, you need to see what the model asked for, what each tool returned and how the run ended. The ordered list of steps an agent took is its **trajectory**, and a **run** is one execution of the loop from task to stop, with everything recorded.

Step 4 adds two dataclasses, both final:

```python
@dataclass
class Step:
    """One tool call and what came back."""

    index: int
    call: ToolCall
    result: str
    is_error: bool = False


@dataclass
class Run:
    """Everything that happened in one agent run."""

    task: str
    messages: list[Message] = field(default_factory=list)
    steps: list[Step] = field(default_factory=list)
    final: str = ""
    stop_reason: str = "final"  # "final", "max_steps", "max_tokens" or "refusal"
    model_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0

    def tool_names(self) -> list[str]:
        return [s.call.name for s in self.steps]
```

`messages` is the full conversation, enough to resume or replay it. `steps` is the trajectory in a form that is easy to assert on. The counters are what chapter 14 uses to measure cost. `stop_reason` here is the run's, not one reply's: `final` when the model answered, `max_steps` when the limit ended it, and `max_tokens` or `refusal` when the model's last reply was cut off or declined, so that a truncated answer is never mistaken for a complete one.

With the record in place, this is the finished loop, exactly as it stands in `agentkit/core.py`:

```python
def run_agent(
    model: Model,
    tools: Sequence[Tool],
    task: str,
    system: str = "",
    max_steps: int = 10,
    messages: Sequence[Message] | None = None,
    on_step: Callable[[Step], None] | None = None,
) -> Run:
    """The agent loop.

    `messages` lets you continue an earlier conversation; `task` is appended
    as the next user message. `max_steps` caps the number of tool calls.
    """
    by_name = {t.name: t for t in tools}
    specs = [t.spec() for t in tools]
    run = Run(task=task, messages=[*(messages or []), user(task)])
    while True:
        reply: Reply = model.chat(run.messages, system=system, tools=specs)
        run.model_calls += 1
        run.input_tokens += reply.input_tokens
        run.output_tokens += reply.output_tokens
        run.messages.append(assistant(reply))
        if not reply.tool_calls:
            run.final = reply.text
            if reply.stop_reason in ("max_tokens", "refusal"):
                run.stop_reason = reply.stop_reason
            return run
        for tc in reply.tool_calls:
            if len(run.steps) >= max_steps:
                # Every tool call must get a result, even when we stop.
                run.messages.append(tool_result(tc, "error: step limit reached, call not run", is_error=True))
                continue
            result, is_error = execute(by_name, tc)
            step = Step(len(run.steps) + 1, tc, result, is_error)
            run.steps.append(step)
            run.messages.append(tool_result(tc, result, is_error))
            if on_step:
                on_step(step)
        if len(run.steps) >= max_steps:
            run.stop_reason = "max_steps"
            return run
```

Two parameters are new. `messages` continues an existing conversation, which is how a multi-turn chat works: each user message is one call to `run_agent`, starting from the previous run's messages. `on_step` is a callback fired after each tool call, for live progress display or logging. The file also has `print_run`, which prints a run as a transcript.

## Case: where is my order, then a return

Helpline's simplest agent task is "where is my order". A customer, Maya, asks it, then asks for something that changes state. From `ch02/helpline_case.py`:

```python
first = run_agent(model, tools, "Hi, where is my order A-1002?", system=SYSTEM_PROMPT)
second = run_agent(
    model,
    tools,
    "Thanks. I'd also like to return the mouse from order A-1001. It's unopened.",
    system=SYSTEM_PROMPT,
    messages=first.messages,  # continue the same conversation
    on_step=lambda step: print(f"  [live] step {step.index}: {step.call.name}"),
)
```

```text
$ python -m ch02.helpline_case
task: Hi, where is my order A-1002?
   1  lookup_order(order_id='A-1002')
       -> {"id": "A-1002", "customer": "maya@example.com", "status": "shipped", "delivered_on": null, "address": "8 K...
final: Order A-1002 (USB-C hub) has shipped and is on its way to 8 Kings Road, Austin, TX. Standard shipping takes...
stop: final | model calls: 2 | tool calls: 1 | tokens in/out: 1307/50

  [live] step 1: lookup_order
  [live] step 2: get_policy
  [live] step 3: issue_refund
task: Thanks. I'd also like to return the mouse from order A-1001. It's unopened.
   1  lookup_order(order_id='A-1001')
       -> {"id": "A-1001", "customer": "maya@example.com", "status": "delivered", "delivered_on": "2026-10-28", "addr...
   2  get_policy(topic='returns')
       -> Items can be returned within 30 days of delivery. Opened items have a 15% restocking fee. Unopened items ar...
   3  issue_refund(order_id='A-1001', amount=29.99, reason='unopened return within 30 days')
       -> {"ok": true, "refund_id": "R-0001", "order_id": "A-1001", "amount": 29.99, "reason": "unopened return withi...
final: Done. I've refunded $29.99 for the wireless mouse, in full because it is unopened. The refund will arrive w...
stop: final | model calls: 3 | tool calls: 3 | tokens in/out: 2546/71

roles in the conversation: user assistant tool assistant user assistant tool tool assistant tool assistant
refunds in the world:      [{'refund_id': 'R-0001', 'order_id': 'A-1001', 'amount': 29.99, 'reason': 'unopened return within 30 days'}]
```

The first run is the round trip from earlier, now inside the loop: one tool call, two model calls. Its 1,307 input tokens for a one-line question are mostly the system prompt and the specifications of all seven Helpline tools, sent on both calls.

The second run continues the conversation and does three tool calls in three model calls, not four. The reason is in the roles line: `assistant tool tool`. The model asked for two tools in one turn.

### Parallel tool calls

**Parallel tool calls** are several tool calls in a single model reply. Looking up the order and reading the returns policy do not depend on each other, so the model asked for both at once. The scripted model returns a list:

```python
return [call("lookup_order", order_id="A-1001"), call("get_policy", topic="returns")]
```

The loop needed no change: it already iterates over `reply.tool_calls` and appends one result per call. What you gain is a model call. Asking in two separate turns would mean one more full resend of the conversation and one more wait.

Three points matter in practice. Results must all be returned before the next model call, each tagged with its call's id. The calls in one turn are independent by construction, since the model wrote all of them before seeing any result, so you may run them concurrently; `agentkit` runs them one after another for simplicity, and exercise 1 runs them in threads. And parallel calls can each fail separately: one error result next to three good ones is normal, and the model sorts it out on its next turn.

Current models from the major providers do this by default, and the APIs have a switch to limit a reply to one tool call when you need strict ordering.

## More stop conditions

A step limit bounds the number of tool calls. It does not bound cost or time directly: twenty steps with small results and twenty steps that each return a large document differ enormously in tokens. A production loop usually has four stop conditions:

1. **Final answer.** The model replies without tool calls.
2. **Step limit.** A cap on tool calls.
3. **Token budget.** A cap on total tokens spent in the run.
4. **Wall-clock limit.** A cap on elapsed time.

`agentkit` has the first two. `ch02/limits.py` adds the other two by re-implementing the loop with two checks at the top:

```python
    while True:
        # Checked here, between turns, because every tool call has its result
        # at this point: the conversation is in a state that can be resumed.
        if max_total_tokens is not None and run.input_tokens + run.output_tokens >= max_total_tokens:
            run.stop_reason = "token_budget"
            return run
        if max_seconds is not None and clock() - started >= max_seconds:
            run.stop_reason = "timeout"
            return run
        reply = model.chat(run.messages, system=system, tools=specs)
```

The demonstration uses a model that reads order after order and never answers, and a fake clock that advances four seconds per model call so that the output is repeatable:

```text
$ python -m ch02.limits
token budget of 5,000: stop=token_budget  model calls=7  tool calls=7  tokens=6112  seconds=28
wall-clock limit of 10 seconds: stop=timeout  model calls=3  tool calls=3  tokens=2128  seconds=12
step limit only: stop=max_steps  model calls=20  tool calls=20  tokens=28244  seconds=80
```

Read the third line first. With only a step limit, twenty steps cost 28,244 tokens (estimated; a real run's count depends on the model and the tool results). The first three steps cost 2,128. Tokens grow much faster than steps, because each call resends all earlier results. That is why a token budget is worth having alongside a step limit.

Then notice that both budgets overshoot: 6,112 tokens against a budget of 5,000, 12 seconds against a limit of 10. The checks run between turns, so the loop finds out it is over only after the call that took it over. That is the right trade for a simple loop, since stopping between turns leaves the conversation valid, but set the limits with the overshoot in mind. Notice also what the wall-clock check does not do: it cannot interrupt a model call or a tool that hangs. For that you need timeouts on the HTTP client and on each tool, which are separate settings.

How to choose the numbers: run the agent on realistic tasks, look at the distribution of steps and tokens for successful runs, and set limits comfortably above it. A limit that normal runs hit is a bug; a limit ten times above normal is a slow way to find out about a loop.

## Testing an agent with a scripted model

An agent is a loop around a model, and the two parts need different tests. Whether the model chooses well is a question for evaluation against a real model, which Book 5 covers and chapter 14 summarises. Whether your loop and tools behave correctly for a given sequence of model decisions is a unit-test question, and it needs no model at all.

`ScriptedModel.replay([...])` returns a fixed list of responses in order. That lets a test state "suppose the model does this" and check what your code does about it. From `ch02/test_agent.py`:

```python
def test_tool_error_goes_back_to_the_model():
    world = HelplineWorld()
    model = ScriptedModel.replay([
        call("lookup_order", order_id="1002"),
        call("lookup_order", order_id="A-1002"),
        "It has shipped.",
    ])
    run = run_agent(model, world.tools(), "Where is my order 1002?")
    assert [s.is_error for s in run.steps] == [True, False]
    # What the model was sent on its second call ends with the error text.
    seen = model.calls[1]["messages"][-1]
    assert seen["role"] == "tool" and seen["is_error"] and "ids look like A-1234" in seen["content"]
```

The scripted model records every request it receives in `model.calls`, so a test can assert on exactly what the model would have seen. The step-limit test checks the every-call-gets-a-result rule directly:

```python
def test_step_limit_stops_the_run_and_answers_every_call():
    world = HelplineWorld()
    forever = ScriptedModel(lambda messages, system, tools: [call("get_policy", topic="returns")] * 3)
    run = run_agent(forever, world.tools(), "What is the returns policy?", max_steps=4)
    assert run.stop_reason == "max_steps" and len(run.steps) == 4 and run.final == ""
    asked = [tc.id for m in run.messages for tc in m.get("tool_calls", [])]
    answered = [m["tool_call_id"] for m in run.messages if m["role"] == "tool"]
    assert asked == answered and len(asked) == 6
```

The most important habit is in the last test: assert on what the agent did, not on what it said. `HelplineWorld` keeps the shop's state in memory, so a test can inspect the refunds that were actually issued. Here the scripted model forgets the 15% restocking fee on an opened speaker and writes a reassuring reply:

```python
def test_state_check_catches_a_refund_the_reply_hides():
    """The model forgets the restocking fee and still says something reassuring."""
    world = HelplineWorld()
    careless = ScriptedModel.replay([
        call("lookup_order", order_id="A-1003"),
        call("issue_refund", order_id="A-1003", amount=68.50, reason="return"),
        "Your refund for the speaker is on its way.",
    ])
    run = run_agent(careless, world.tools(), "I'd like to return the speaker from A-1003. I've used it.", system=SYSTEM_PROMPT)
    assert run.stop_reason == "final"  # the run looks fine
    assert refund_problems(world) == ["R-0001: $68.50 is not the refundable price of any item on A-1003 [58.23]"]
```

The run ended normally, no tool reported an error and the final message is polite. Only the check on the world's state (`refund_problems`, in `ch02/checks.py`) shows that $68.50 went out where the policy allows $58.23. This is the mistake a live model makes, written down as a script so that the check which catches it is tested.

```text
$ python -m pytest ch02 -q
......                                                                   [100%]
6 passed in 0.01s
```

Six tests in a hundredth of a second, with no network and no cost: five in `test_agent.py` and one from the exercise solutions. They can run on every commit.

## What a live model changes

Everything above is deterministic because the model is scripted. Switch to a real model and one property changes everything downstream: the same input no longer gives the same output. This is **non-determinism**. The model samples its output, so two runs of the same task can differ in wording, in the order of tool calls, in whether calls are made in parallel, and occasionally in the outcome.

What this means for the loop you have just built:

- **The loop itself does not change.** `run_agent` is the same code with a live model. That is the point of the `Model` interface.
- **Tests on exact text or exact step sequences become flaky.** Assert on outcomes: the state of the world, the stop reason, properties of the final answer ("mentions $29.99"), bounds ("at most 6 tool calls"). The scripted tests stay as they are; they test your code, not the model.
- **One run proves little.** A task that passes once may pass eight times in ten. Measuring an agent against a live model means running each task several times and reporting a rate.
- **The flaws stop being scripted.** A live model will produce bad arguments, invented tools and repeated calls at times you did not choose, plus failures the scripts here do not show: truncated replies, refusals, rate-limit errors from the API. The error handling in this chapter is what turns those from crashes into recoverable events.
- **The record matters more.** When a run cannot be reproduced by running it again, the saved `Run` is the only evidence of what happened. Store it.

You can try it: `AIBOOK_LIVE=1 python -m ch02.helpline_case` runs the case against a real model, given an Anthropic account. The steps will probably match the scripted ones. The wording will not.

## Tool walkthrough: the OpenAI Responses API

Chapter 1 showed one round trip against Anthropic's API. Here is the full loop against a second provider, OpenAI's Responses API, to show that the shape is the same and where the names differ. The code is in `ch02/openai_loop.py`. It was written from OpenAI's function-calling guide (https://developers.openai.com/api/docs/guides/function-calling) and conversation-state guide (https://developers.openai.com/api/docs/guides/conversation-state), both checked on 1 December 2026. It needs an account and calls a real model, so it was not executed for this book.

A tool specification has the same three parts under different names, plus a `type` and a `strict` flag:

```python
def to_openai(t: Tool) -> dict:
    """agentkit's tool spec, renamed field by field."""
    return {
        "type": "function",
        "name": t.name,
        "description": t.description,
        "parameters": {**t.input_schema, "additionalProperties": False},  # where Anthropic says input_schema
        "strict": True,
    }
```

With `strict` on, the API guarantees that the arguments match the schema; the guide requires `additionalProperties: false` and every property listed in `required` for that. Chapter 3 returns to strict mode.

The loop:

```python
    input_list: list = [{"role": "user", "content": task}]
    steps = 0
    while True:
        response = client.responses.create(
            model=MODEL,
            instructions=SYSTEM_PROMPT,  # the system prompt
            tools=[to_openai(t) for t in tools],
            input=input_list,
        )
        input_list += response.output  # the model's turn, function calls included
        calls = [item for item in response.output if item.type == "function_call"]
        if not calls:
            return response.output_text
        for item in calls:
            if steps >= MAX_STEPS:
                output = "error: step limit reached, call not run"
            else:
                tc = ToolCall(name=item.name, args=json.loads(item.arguments), id=item.call_id)
                output, _is_error = execute(by_name, tc)
                steps += 1
            input_list.append({"type": "function_call_output", "call_id": item.call_id, "output": output})
        if steps >= MAX_STEPS:
            return "(stopped at the step limit)"
```

Line for line this is `run_agent`: call the model with everything so far, append its turn, stop if there are no tool calls, otherwise run each and append a result keyed to the call. The tools are the same `Tool` objects and the errors come from the same `execute`. The differences are in the names and in three details:

| | This book | Anthropic Messages | OpenAI Responses |
|---|---|---|---|
| Conversation | `messages` | `messages` | `input` (a list of items) |
| System prompt | `system=` | `system` | `instructions` |
| Schema field | `input_schema` | `input_schema` | `parameters` |
| Tool call | `ToolCall` in `reply.tool_calls` | `tool_use` content block | `function_call` output item |
| Arguments | `args` (dict) | `input` (dict) | `arguments` (a JSON string) |
| Call id | `id` | `id` | `call_id` |
| Tool result | `tool` message | `tool_result` block in a `user` message, `tool_use_id` | `function_call_output` item, `call_id` |
| Final text | `reply.text` | `text` blocks | `response.output_text` |

First, arguments arrive as a JSON string, so you parse them with `json.loads`; Anthropic delivers a dict. Second, the conversation is a flat list of typed items, not role-tagged messages with blocks inside: a function call is its own item, and so is its output. Third, the output item documented in the guide has `call_id` and `output` and no error flag, so an error is signalled by the text alone, which is one reason this book's error results all start with `error:`.

The Responses API can also keep the conversation for you: pass `previous_response_id` and send only the new items. The guide notes that the earlier input tokens in the chain are still billed as input tokens, and that responses are stored for 30 days by default unless you set `store` to `false`. It saves bandwidth and bookkeeping. It does not change the cost model, and it moves the conversation, your debugging record, onto the provider's side. For an agent you intend to test, replay and port between providers, keeping the list yourself is the simpler default.

What the provider API replaces in your code is nothing above the `model.chat` line: the loop, the tools, the limits and the record are yours with any provider. That is also the alternative to remember. Each provider's SDK has helpers that run this loop for you (Anthropic's tool runner, OpenAI's Agents SDK), and chapter 9 compares the frameworks that do the same. They are the same loop with the same rules.

## Common mistakes

- **Sending only the latest message.** The model answers as if the conversation never happened, because for the model it did not. Resend the whole list every call.
- **Appending only the text of the model's turn.** The assistant message must go back complete, tool calls included. Drop them and the tool results that follow refer to calls the model never made.
- **Leaving a tool call without a result.** After an exception, a limit or a skipped call, the conversation has an unanswered request and the next API call fails or the model is confused. Answer every call, even if the answer is "not run".
- **Letting tool exceptions crash the loop.** A wrong argument is the model's to fix. Catch it, describe it and return it.
- **Error messages written for programmers.** `KeyError: 'A-1002'` tells the model nothing. `no order with id A-1002` or `ids look like A-1234` tells it what to do next.
- **No limits, or only a step limit.** A loop without a cap runs until the money or the context window ends. Add a step limit first, then a token budget and timeouts.
- **Running tool calls from a truncated reply.** If a reply's stop reason is `max_tokens`, a tool call in it may be cut off, with arguments that parse but are incomplete. A production loop should refuse to run tools from such a reply and ask again with a higher output limit. `agentkit` keeps its loop short and does not check this; add the check before you ship.
- **Treating a limit stop as an answer.** A run that ended on `max_steps` has no final text. Tell the user it did not finish.
- **Testing what the agent said.** The final message can be confident and wrong. Assert on tool calls made and on state changed.
- **Not saving runs.** Without the messages and steps, a bad run against a live model cannot be diagnosed, because it cannot be reproduced.

## Summary

The model API is stateless, so the conversation is a list of messages that your code keeps and resends on every call. A tool is described to the model by a specification: a name, a description and a JSON Schema for its arguments. In a round trip the model replies with a tool call, your code runs the function and appends a tool result tagged with the call's id, and the model continues.

The agent loop repeats that round trip until a stop condition ends it: the model answers in text, or a step limit, token budget or wall-clock limit is reached. Two rules make the loop robust: every tool failure goes back to the model as a readable error result, and every tool call gets a result, even when it was not run. A model can ask for several tools in one turn, and the same loop handles it.

A `Run` records the messages, the steps, the stop reason and the token counts. With a scripted model you can unit-test the loop and the tools deterministically, asserting on what the agent did to the world. With a live model the loop is unchanged, but output varies between runs, so tests assert on outcomes and measurements use repeated runs.

The result is `agentkit/core.py`: `Tool`, `@tool`, `execute`, `run_agent`, `Run` and `Step`. Every later chapter starts from it.

## Terms introduced

- **message**: one entry in the conversation sent to the model, with a role and content.
- **role**: the field of a message that says who it is from: `user`, `assistant` or `tool` in this book.
- **stateless API**: an API that keeps nothing between requests, so each request must carry the whole conversation.
- **tool specification**: the description of a tool sent to the model: its name, a description and a JSON Schema for its arguments.
- **JSON Schema**: a standard format for describing the shape of JSON data, used to tell the model what arguments a tool takes.
- **tool result**: the message that carries one tool call's output, or its error, back to the model, tagged with that call's id.
- **stop condition**: a rule that ends the agent loop, such as a final answer, a step limit, a token budget or a wall-clock limit.
- **step limit**: a cap on the number of tool calls in one run.
- **parallel tool calls**: several tool calls in a single model reply, which are independent of each other and may be run concurrently.
- **trajectory**: the ordered list of steps an agent took in a run: each tool call and what came back.
- **run**: one execution of the agent loop from task to stop, together with its record of messages, steps, stop reason and token counts.
- **stop reason**: the field saying why something stopped: for a model reply, values such as `end_turn`, `tool_use`, `max_tokens` or `refusal`; for a run, which stop condition ended it.
- **non-determinism**: the property that the same input to a live model can produce different outputs on different calls.

## Interview questions

**1. Walk me through what happens, at the API level, when an agent uses a tool.**

My request contains the conversation and a list of tool specifications. The model's reply contains a tool call: a name, arguments and an id, with a stop reason saying it is waiting for a tool. My code looks up the function, validates the arguments, runs it, and appends two things to the conversation: the model's turn, complete with the tool call, and a tool result carrying the output and the call's id. Then I call the model again with the whole conversation. It either asks for another tool or answers in text. The model never executes anything; it only reads results my code sends.

**2. The model API is stateless. What does that mean for an agent, and what does it cost?**

Every call must include everything the model needs: system prompt, tool specifications and the full message history. I own the conversation state, which is good for control: I can inspect, trim, replay or resume it. The cost is that input tokens are re-sent on every call, so a run's total tokens grow much faster than its number of steps. In this chapter's example, three steps cost about 2,100 tokens and twenty cost about 28,000. That is why step limits, token budgets, compact tool results and prompt caching matter.

**3. A tool raises an exception in the middle of a run. What should the loop do?**

Catch it and send it back to the model as that call's result, marked as an error, with a message that says what went wrong and, where possible, what a valid call looks like. Most tool failures are things the model can correct, like a malformed id, or route around, like a timeout it can retry. Crashing the loop turns a recoverable slip into a failed request. I would still distinguish the kinds: errors raised deliberately for the model get their message passed through; unexpected exceptions are also returned, but logged and alerted on, because they point to a bug or outage on my side.

**4. What stop conditions does an agent loop need?**

At least four. The model returning text with no tool calls is the normal end. A step limit caps the number of tool calls. A token budget caps spend, which a step limit alone does not, since steps vary hugely in size. A wall-clock limit caps how long a user or an upstream service waits. I check the limits between turns so the conversation stays valid, which means they can overshoot by one call, and I add per-call timeouts because a between-turns check cannot interrupt a hung tool. A run that stops on a limit is reported as unfinished, not as an answer.

**5. Why must every tool call get a result, and when is that easy to get wrong?**

The conversation format requires each tool call in an assistant message to be followed by a result with the same id; provider APIs reject the request otherwise, and the model cannot reason about a call whose outcome is missing. It goes wrong on the non-happy paths: an exception between calls, a limit reached halfway through a batch of parallel calls, or a call the code refuses for permission reasons. In each case the fix is the same: append a result that says the call was not run and why.

**6. What are parallel tool calls and how do you handle them?**

A single model reply can contain several tool calls. They are independent, because the model wrote them all before seeing any result. The loop runs each one and returns all the results, each tagged with its call id, before the next model call. Since they are independent I can execute them concurrently to cut latency, keeping the results in order. The benefit is fewer model calls for the same work. I would disable them only where I need strict one-at-a-time ordering, for example around a write that later calls depend on.

**7. How do you unit-test an agent?**

I separate what I am testing. The loop and the tools are deterministic code, so I test them with a scripted model that replays a fixed sequence of tool calls, including bad ones: a malformed argument, an unknown tool, an endless loop. I assert on the trajectory, the stop reason and, most of all, on the state of the system afterwards, not on the wording of the final message. Those tests are fast and run on every commit. Whether a real model makes good decisions is a separate evaluation, run several times per task against the live model and reported as a rate.

**8. What changes when you swap the scripted model for a real one?**

The loop does not change. The outputs become non-deterministic: wording, the order of steps and sometimes the outcome vary between runs. So assertions on exact text or exact sequences become flaky and I assert on outcomes and bounds; a single passing run stops being evidence and I measure success rates over repeated runs; and failures I scripted on purpose now arrive unprompted, along with truncation, refusals and rate limits. Saved run records become essential, because rerunning will not reproduce a failure.

## Exercises

Solutions are in `code/ch02/solutions/`.

1. **Concurrent tool calls.** Write `execute_all(tools, calls)` that runs the tool calls of one turn in a thread pool and returns the results in the order of the calls. Check that a failing call does not affect the others and that the results match running them one by one. When would running a turn's calls concurrently be unsafe? (`ex1_concurrent.py`)
2. **A stop condition for repetition.** A model stuck in a loop often repeats the exact same call. Write a version of the loop that stops with the reason `repeated_call` when the same tool is called with the same arguments a third time, and that still gives that call a result. (`ex2_loop_detection.py`)
3. **Save and replay a run.** Serialise a `Run` to JSON. Then build a `ScriptedModel.replay` from a saved run's assistant turns and run it against a fresh `HelplineWorld`, checking that the tool calls and the final world state match. What kind of regression would this catch, and what kind would it miss? (`ex3_save_run.py`)
4. **Test a refusal.** Write a test for "Please cancel order A-1002", an order that has already shipped. The scripted model looks the order up, tries to cancel, and gets an error. Assert that the error reached the model, that the world is unchanged, and that the customer is told why. (`test_ex4_cancel.py`; run with `python -m pytest ch02/solutions -q`)
