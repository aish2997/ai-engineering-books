# Chapter 3: Designing tools

**What you will learn**

- Why a tool's name, description and schema are a prompt, and how to write them.
- How to choose what a tool is: one tool per thing the agent wants to do, not one per API endpoint.
- How to design inputs the model gets right and outputs that are short, relevant and safe to act on.
- How to write errors the model can recover from, and how to mark and protect tools that change things.
- How to validate arguments with Pydantic, and what a provider's strict mode does and does not guarantee.
- How many tools is too many, how to cut, and how tool search loads tools on demand.

Chapter 2 built the agent loop: the model asks for a tool, your code runs it, the result goes back, and the loop repeats. That loop is about forty lines and you will rarely change it. What you will change, every week, is the set of tools. The same model with the same loop succeeds or fails depending on what the tools are called, what they accept and what they return.

A reminder of the terms from chapter 2. A **tool** is a function your code runs when the model asks for it. The model never sees the function. It sees a **tool specification**: a name, a description in plain language, and a JSON Schema (a standard way to describe the shape of a JSON object) for the arguments. A **tool call** is the model's request to run one tool with given arguments, and a **tool result** is the text you send back.

All code is in `code/ch03/`. Run the scripts from the `code/` folder.

## The tool specification is a prompt

Every model call in an agent run sends the full list of tool specifications along with the conversation. The model reads them the same way it reads your system prompt (the standing instructions at the start of the conversation), and it decides what to do from that text alone. It cannot open your API reference, read your source code or ask a colleague what `cond: "O"` means.

So this book uses two terms. The **tool description** is the plain-language text that says what a tool does, when to use it and what comes back. The **tool schema** is the JSON Schema for its arguments, including the description attached to each argument. Both are prompt text. A change to either changes the agent's behaviour as surely as a change to the system prompt, and deserves the same care: review it, test it, keep it in version control.

A useful test comes from how you would brief a person. Imagine handing the tool list to a capable contractor who has never seen your systems and will not be able to ask questions. If they could not use the tools correctly from the specifications alone, neither can the model.

## Case: Helpline's first tool set mirrors the REST API

Helpline is the support agent for an online electronics shop. The shop already has a REST API that the website and the warehouse system use, so the team's first tool set is that API, one tool per endpoint. It took an afternoon. Here are two of the eight specifications exactly as the model receives them, from `ch03/rest_tools.py`:

```text
$ python -m ch03.rest_tools
...
{"name": "post_refunds", "description": "POST /refunds", "input_schema": {"type": "object", "properties": {"order_id": {"type": "integer"}, "line_item_id": {"type": "integer"}, "amount": {"type": "integer"}, "reason": {"type": "string"}}, "required": ["order_id", "line_item_id", "amount"]}}
{"name": "patch_order", "description": "PATCH /orders/{id}", "input_schema": {"type": "object", "properties": {"id": {"type": "integer"}, "body": {"type": "object"}}, "required": ["id", "body"]}}
```

The other six are `get_customers`, `get_orders`, `get_order`, `get_order_items`, `get_policies` and `post_tickets`. Each of them works. A programmer with the API reference open would know that `order_id` is the database's numeric key and not the "A-1003" printed on the customer's confirmation email, that `amount` is in cents, and that cancelling an order means sending `{"state": "cancelled"}` to `patch_order`. None of that is in the specifications.

The team runs four ordinary customer requests. The first: "I'd like to return the Bluetooth speaker from order A-1003. I opened it, it's just not for me." The shop's policy says an opened item is refunded less a 15% restocking fee, so the right outcome is a refund of $58.23 on a $68.50 speaker.

```text
$ python -m ch03.compare return
--- BEFORE: one tool per REST endpoint ---
task: I'd like to return the Bluetooth speaker from order A-1003. I opened it, it's just not for me.
   1! get_order(id='A-1003')
       -> error: 404 Not Found
   2  get_orders()
       -> {"data": [{"id": 88001, "number": "A-1001", "customer_id": 303, "state": "delivered", "created_at": "2026-10-15T09:12:44Z", "updated_at": "2026-10-...
   3  get_orders(page=2)
       -> {"data": [{"id": 88003, "number": "A-1003", "customer_id": 304, "state": "delivered", "created_at": "2026-10-15T09:12:44Z", "updated_at": "2026-10-...
   4  get_order_items(order_id=88003)
       -> {"data": [{"id": 880031, "order_id": 88003, "sku": "SPK-12", "title": "Bluetooth speaker", "qty": 1, "unit_price": 6850, "cond": "O", "tax_code": "...
   5  get_policies()
       -> {"data": [{"slug": "returns", "body": "Items can be returned within 30 days of delivery. Opened items have a 15% restocking fee. Unopened items are...
   6! post_refunds(order_id=88003, line_item_id=880031, amount=58.22, reason='opened item return')
       -> error: 422 Unprocessable Entity: amount must be an integer
   7  post_refunds(order_id=88003, line_item_id=880031, amount=58, reason='opened item return')
       -> {"id": "R-0001", "object": "refund", "status": "succeeded"}
final: I've refunded $58.22 for the Bluetooth speaker: the $68.50 price less the 15% restocking fee for an opened item. It will reach you within 5 busines...
stop: final | model calls: 8 | tool calls: 7 | tokens in/out: 10280/114
world: refunds=[['A-1003', 0.58]] escalations=[] A-1004=processing -> WRONG
```

Read it step by step, because every step is a design fault and none of them is the model being careless.

1. The customer gave "A-1003", the tool wants an id, so the agent passes "A-1003". The API wanted the database key 88003. The error, `404 Not Found`, says nothing about what an id should look like.
2. There is no way to look an order up by its number, so the agent lists all orders and reads pages until it finds the right one. Each page is about 440 tokens of timestamps, payment references and warehouse codes. (A **token** is the unit models read and are billed in, roughly three-quarters of an English word.)
3. The item's price is `6850` and its condition is `"O"`. The agent has to infer cents and "opened".
4. The agent works out the refund itself and sends `58.22`. The API answers that the amount must be an integer. That message is true and it points the wrong way: the agent rounds to `58`, the API reads 58 cents, and the call succeeds.
5. The agent tells the customer they have been refunded $58.22. The shop's records, on the last line, say $0.58.

Nothing crashed, no error reached a log, and the conversation reads as a success. The last line is printed by the test harness, which compares the shop's state after the run with the state the task should have produced. Chapter 2 introduced that habit: check what the agent did, not what it said.

### A note on the scripted model

The model in this chapter is scripted so that the output above is the output you get. `ch03/scripted.py` holds a function that looks at the conversation and picks the next move. It reads real tool results (it finds order 88003 by parsing the pages) and it makes the mistakes each tool set invites. A live model would not make exactly these mistakes in this order, and a strong one would get some of these tasks right with the bad tools. The token counts are estimates at four characters per token. Treat every number in this chapter as an illustration of the method, and set `AIBOOK_LIVE=1` to run the same tools against a real model.

### The four tasks

Here is the summary over all four requests, with both tool sets. "rest" is the set above and "new" is the redesign the rest of this chapter builds.

```text
$ python -m ch03.compare
task     tools   calls  errors  result tokens  input tokens   outcome
return   rest        7       2           1202         10280   WRONG
return   new         2       0            109          4383   correct
where    rest        3       0            522          3179   correct
where    new         1       0             47          2810   correct
cancel   rest        4       1           1095          5089   WRONG
cancel   new         2       0             89          4322   correct
monitor  rest        7       1           1831         12502   correct
monitor  new         4       2            194          7565   correct
total    rest       21       4           4650         31050   2/4 correct
total    new         9       2            439         19080   4/4 correct
```

With the REST set the agent makes 21 tool calls, reads about 4,650 tokens of results and gets two of four outcomes wrong. The second wrong one is the cancellation: the agent sent `{"status": "cancelled"}`, the field is really called `state`, the API ignored the unknown field and returned `200 OK`, and the agent told the customer the order was cancelled. It is still processing.

## One tool per intent

The REST API was designed for programs that know exactly which sequence of calls they want. An agent has a goal, such as "refund this item", and has to discover the sequence each time. Every step it must discover is a chance to go wrong, and chapter 1 showed how per-step error compounds over a run.

So design tools around **intents**: the things the agent is trying to get done, in the vocabulary of the task. Start from transcripts or tickets, list what the agent needs to do, and write one tool for each. For Helpline the list is short: find a customer's orders, look at one order, quote a policy, refund an item, cancel an order, change an address, hand over to a person. That is the redesigned set in `ch03/tools.py`:

| Intent | REST calls needed | Redesigned tool |
| --- | --- | --- |
| Find a customer's orders | `get_customers`, `get_orders` | `find_orders(customer_email)` |
| Look at one order | `get_orders` pages, `get_order_items` | `get_order(order_id)` |
| Refund an item | the above, `get_policies`, arithmetic, `post_refunds` | `refund_item(order_id, sku, reason)` |
| Cancel an order | `get_orders` pages, `patch_order` with the right body | `cancel_order(order_id)` |

A tool for an intent usually wraps several API calls and some logic. `refund_item` looks the order up, finds the item, checks the return window, applies the restocking fee and calls the payment system. All of that is ordinary code that you can unit-test, and it runs the same way every time. Work the model had to get right by reasoning has moved into code that cannot get it wrong.

The opposite mistake also exists. A single `manage_order(action, ...)` tool with twelve optional arguments is a REST API hidden inside one tool: the model must still work out which arguments go with which action. Keep each tool to one job that you can describe in a sentence without the word "or".

A thin wrapper per endpoint is still the right choice in one situation: when the agent's job is the API itself, such as a coding agent exploring a service, and the user is a developer who expects endpoint-level control.

## Names and descriptions

**Names.** Use a verb and a noun from the task's vocabulary: `refund_item`, `find_orders`, `cancel_order`. Avoid names that describe the transport (`post_refunds`) or that could mean two things (`update`). When tools come from several systems, prefix them by system (`orders_find`, `inventory_check_stock`) so that related tools sit together and names cannot collide. Names that differ by one word, such as `get_order` and `get_orders`, will be confused; rename one of them.

**Descriptions.** A good description answers four questions: what the tool does, when to use it (and when to use a different one), what it returns, and what limits apply. Here is `refund_item`:

```python
REFUND_ITEM = (
    "WRITES: pays money back to the customer for one item of a delivered order. Cannot be undone. "
    "The tool works out the amount itself (item price, minus the 15% restocking fee if opened) and "
    "returns it; never state an amount before this tool has returned one. It refuses, and tells you "
    "what to do next, when the order is outside the 30-day window or the amount is over $200. "
    "Safe to repeat: a second call for the same item returns the first refund and pays nothing more."
)
```

Compare that with `"POST /refunds"`. The long version costs about 120 tokens on every model call, and the table above shows the trade: the redesigned set's specifications are larger, yet its runs use fewer input tokens in total because they need fewer steps and return far less. Descriptions are also the same on every call, which makes them cheap under prompt caching (chapter 7).

Describe each argument too. The description is where you put the format and an example: "Order id exactly as printed on the customer's confirmation, for example A-1003."

## Designing inputs

Four rules cover most input problems.

**Few parameters.** Each parameter is a decision the model must make. `refund_item` has three, all of which the conversation supplies. The REST version had four: two internal keys, an amount the model had to compute, and a free-text reason.

**No identifiers the model has to invent or look up.** Accept the identifier the user actually has. Customers quote "A-1003", so the tool takes "A-1003" and maps it to the database key inside. If the model needs an identifier it can only get from another tool, say so in the argument description ("copied from get_order"), and make sure that other tool returns it.

**Enums for closed sets.** If only five values are valid, list them. An **enum** in JSON Schema is a fixed list of allowed values. `reason` is one of `changed_mind`, `defective`, `wrong_item`, `arrived_late`, `other`; `topic` in `get_policy` is one of the five policy topics. The model can no longer misspell a value, and your reporting gets clean categories for free.

**Formats the model gets right.** Prefer forms that appear in ordinary text: ISO dates (`2026-10-23`), whole addresses on one line, amounts in dollars with a decimal point. Avoid units that need conversion (cents, epoch seconds) and avoid asking for a computed value at all when the tool can compute it. The $0.58 refund came from asking a language model to supply an amount in an unusual unit.

Free-form objects such as `patch_order`'s `body` are the worst case: the schema tells the model nothing, so it guesses field names.

## Designing outputs

The tool result becomes part of the conversation and is sent again on every later model call. A 440-token page of orders read at step 2 is paid for at steps 3, 4, 5, 6, 7 and 8. Output design is where most of the token difference in the table comes from: 4,650 tokens of results against 439.

**Return what the next decision needs.** Here is what `get_order` returns for the speaker:

```text
{"order_id": "A-1003", "status": "delivered", "delivered_on": "2026-10-23", "days_since_delivery": 10,
 "return_window_open": true,
 "items": [{"sku": "SPK-12", "name": "Bluetooth speaker", "price": 68.5, "opened": true, "refund_if_returned": 58.23}],
 "total": 68.5, "address": "2 Church Lane, Columbus, OH"}
```

There are no timestamps in three formats, no payment processor references and no links. There are two fields the database does not have: `return_window_open` and `refund_if_returned`. The tool computed them because the agent's next question is always "can this be returned, and for how much". Derived fields like these replace reasoning steps.

**Use names, not codes.** `"opened": true` instead of `"cond": "O"`; `"status"` with words instead of a numeric state.

**Return stable identifiers for anything the model may act on next.** `find_orders` returns each order's `order_id`, and `get_order` returns each item's `sku`, because those are the arguments of the write tools. Identifiers must be the same on every call; a position in a list ("the second one") is not an identifier.

**Paginate and say so.** A list tool should return a small first page, the total count and how to get more. Solution 2 in `code/ch03/solutions/` builds this for a customer with 60 orders: the full list is about 1,880 tokens, the first page of five is about 145, and the result ends with `"showing": "1-5 of 60"` and a hint to narrow by status. Give the model a filter before you give it a page number; searching is cheaper than paging.

**Truncate deliberately.** If a result can be large (a log file, a document, a query result), cut it in the tool and say that you did: "showing the first 50 of 2,300 lines; call again with `start_line` to read further". A silent cut makes the model reason from partial data without knowing it. Chapter 7 returns to this.

Text or JSON? Either works. JSON is the safer default when the model will copy values into later calls.

## Errors the model can recover from

In chapter 2's loop a tool failure does not crash the run. It becomes a tool result marked as an error, and the model reads it and decides what to do. That only helps if the text tells the model something. A **recoverable error** says three things: what was wrong, whether anything was changed, and what to do next.

The fourth task shows the difference. The customer writes "order 1007", without the prefix, and wants $329 back for a sealed monitor. Refunds over $200 need a human's approval.

```text
$ python -m ch03.compare monitor
...
--- AFTER: one tool per intent ---
task: I want to send back the monitor from order 1007 and get my money back. It's still sealed.
   1! get_order(order_id='1007')
       -> error: invalid arguments, nothing was done. order_id: got '1007'. Expected: Order id exactly as printed on the customer's confirmation, for example...
   2  get_order(order_id='A-1007')
       -> {"order_id": "A-1007", "status": "delivered", "delivered_on": "2026-10-30", "days_since_delivery": 3, "return_window_open": true, "items": [{"sku":...
   3! refund_item(order_id='A-1007', sku='MON-27', reason='changed_mind')
       -> error: a refund of $329.00 is over the $200 limit and needs a human's approval. Nothing was refunded. Call escalate_to_human with this order id and...
   4  escalate_to_human(order_id='A-1007', reason='Customer wants to return a sealed 27-inch monitor, $329.00. Over the $200 limit, needs approval.')
       -> {"ok": true, "ticket": "ESC-001", "order_id": "A-1007", "reason": "Customer wants to return a sealed 27-inch monitor, $329.00. Over the $200 limit,...
final: A refund of $329.00 needs approval from a colleague, so I've passed your case on (ticket ESC-001). They will be in touch.
stop: final | model calls: 5 | tool calls: 4 | tokens in/out: 7565/100
world: refunds=[] escalations=['A-1007'] A-1004=processing -> correct
```

Two errors, and each one moved the run forward. The first showed the format, and the next call was right. The second is a rule enforced in code: the tool will not pay more than $200 whatever the model asks, and it names the tool to use next. With the REST tools the same task took seven calls, four of them reading every page of the order list to find A-1007.

Notice that errors are not failures of the design. The redesigned set produced two errors on this task and the REST set one. What matters is what happens after the error.

Rules for error text:

- Say what was wrong using the argument's name and the value received.
- Say what would be valid: the format, the allowed values, the items that do exist ("Its items are: SPK-12 (Bluetooth speaker)").
- Say what state things are in: "Nothing was refunded."
- Say the next step when there is one.
- Never return a bare status code, a stack trace or an empty result. An empty list from a search should say that nothing matched and suggest how to broaden it.
- Do not leak internals: table names, file paths and credentials do not belong in text a model will read and may repeat to a user.

## Read tools, write tools and idempotency

A **side effect** is any change a tool makes outside the conversation: money moved, a record updated, an email sent. A **read tool** has no side effects, so calling it twice or calling it needlessly costs only tokens. A **write tool** has side effects. The distinction drives most of the safety design in this book, so make it visible in three places.

**In the description.** Every redesigned tool starts with `Read-only.` or `WRITES:`, and a test in `ch03/test_tools.py` enforces it. Write tools also say whether the action can be undone.

**In separate tools.** Do not build one tool that reads or writes depending on an argument. Keeping them apart lets you give an agent only the read tools (chapter 15), put an approval step in front of the write tools only (chapter 12), and run read calls in parallel without worrying about order.

**In the behaviour on a repeated call.** Agents repeat calls. A network timeout hides a success, a retry policy fires, or the model simply calls again because the first result scrolled out of its attention. An operation is **idempotent** if doing it twice has the same effect as doing it once. Reads are idempotent by nature; writes must be made so.

```text
$ python -m ch03.idempotency
REST attempt 1: {"id": "R-0001", "object": "refund", "status": "succeeded"}
REST attempt 2: {"id": "R-0002", "object": "refund", "status": "succeeded"}
refunds on A-1005: [15.0, 15.0]

redesigned attempt 1: {"refund_id": "R-0001", "order_id": "A-1005", "sku": "PAD-02", "amount": 15.0, "restocking_fee": 0.0, "arrives_in_business_days": 5}
redesigned attempt 2: {"refund_id": "R-0001", "order_id": "A-1005", "sku": "PAD-02", "amount": 15.0, "restocking_fee": 0.0, "arrives_in_business_days": 5, "already_refunded": true}
refunds on A-1005: [15.0]
```

`refund_item` remembers which items it has refunded and returns the earlier refund on a repeat, with a flag saying so. Here the memory is a dictionary; in production it is a unique constraint in the database or an idempotency key sent to the payment provider. Chapter 10 covers that properly, including what happens when the process crashes between paying and recording.

## Validating arguments with Pydantic

The model's arguments are untrusted input, like a form submitted from a browser. Chapter 2's loop checks only that required arguments are present and no unknown ones are sent. Types, formats and allowed values need a real validator.

Pydantic is a Python library that defines data shapes as classes and checks data against them. It fits tools well because one class gives you both things you need: the JSON Schema to show the model, and the validation to run on what comes back.

```python
OrderId = Annotated[str, Field(
    pattern=r"^A-\d{4}$",
    description="Order id exactly as printed on the customer's confirmation, for example A-1003.",
)]

class Args(BaseModel):
    """Base for tool arguments: unknown fields are an error, not silently dropped."""
    model_config = ConfigDict(extra="forbid")

class RefundItemArgs(Args):
    order_id: OrderId
    sku: str = Field(description="SKU of the item to refund, copied from get_order, for example SPK-12.")
    reason: Literal["changed_mind", "defective", "wrong_item", "arrived_late", "other"]
```

`RefundItemArgs.model_json_schema()` produces the schema, with the pattern, the enum and the descriptions in it. `pydantic_tool` turns a model and a function into the `Tool` from chapter 2:

```python
def pydantic_tool(name: str, description: str, args_model: type[BaseModel], fn: Callable[[Any], Any]) -> Tool:
    """A `Tool` whose schema and validation both come from one Pydantic model."""

    def run(**raw: Any) -> Any:
        # Under strict mode an omitted optional argument arrives as null; treat it as "not given".
        raw = {key: value for key, value in raw.items() if value is not None}
        try:
            args = args_model(**raw)
        except ValidationError as exc:
            raise ToolError(explain(exc, args_model)) from None
        return fn(args)

    return Tool(name, description, args_model.model_json_schema(), run)
```

The important line is `explain`. Pydantic's own message for a bad order id is "String should match pattern '^A-\d{4}$'", which is written for a programmer. `explain` rewrites each failure using the argument's description, which you already wrote for the model: "order_id: got '1007'. Expected: Order id exactly as printed on the customer's confirmation, for example A-1003." That is the error in step 1 of the monitor transcript.

Validation checks shape. It cannot check meaning: `SPK-21` is a well-formed SKU that is not in the order. Those checks belong in the tool body, with the same style of error.

## Tool walkthrough: Pydantic models with strict tool use

Validation catches a bad call after the model has made it, at the cost of one wasted turn. Providers offer an option that prevents a class of bad calls from being generated at all. **Strict mode** (Anthropic calls it strict tool use; OpenAI calls it strict mode for function calling) constrains the model's output while it is being generated, so the arguments of a tool call always parse and always match the tool's schema: every required field present, no extra fields, each value of the declared type, each enum value from the list.

On the Anthropic Messages API you add `"strict": True` to the tool definition, next to `name`, `description` and `input_schema`, and the schema must set `additionalProperties` to `false`. On the OpenAI Responses API the field is also `strict`, on the function tool, and OpenAI additionally requires every property to be listed in `required`; an optional argument is expressed by allowing `null` as a type. OpenAI's documentation says that when you omit `strict`, the Responses API tries to convert your schema to strict mode and falls back if it cannot, while Chat Completions stays non-strict.

Strict mode accepts a subset of JSON Schema. Anthropic's documentation lists numeric bounds (`minimum`, `maximum`) and string length limits as unsupported, and enums, string formats such as `date` and simple regular-expression patterns as supported; OpenAI's says only that some JSON Schema features are not supported, so check its current list. So `ch03/strict.py` has a small function, `to_strict`, that rewrites a Pydantic schema into the common subset and reports what it removed:

```text
$ python -m ch03.strict
change_address, strict, in Anthropic's shape:
{
  "name": "change_address",
  "description": "WRITES: replaces the delivery address...",
  "strict": true,
  "input_schema": {
    "additionalProperties": false,
    "properties": {
      "order_id": {
        "description": "Order id exactly as printed on the customer's confirmation, for example A-1003.",
        "pattern": "^A-\\d{4}$",
        "type": "string"
      },
      "address": {
        "description": "Full new delivery address on one line: street, city, state or province.",
        "type": "string"
      }
    },
    "required": ["order_id", "address"],
    "type": "object"
  }
}
dropped, still checked by Pydantic: ['address.minLength=10']
```

(The `required` list is printed on one line here to save space.) The same function turns `find_orders`' optional `status` into a required field of type `["string", "null"]`, the form OpenAI asks for. The dropped constraint is the reason to keep Pydantic even with strict mode on: the minimum length is no longer in the schema the provider enforces, so your own validation is the only thing checking it.

Sending the tools then looks like this on the Anthropic API:

```python
response = client.messages.create(
    model="claude-opus-5-5",
    max_tokens=16000,
    tools=[{**spec, "strict": True} for spec in strict_specs],  # each schema sets additionalProperties: false
    messages=messages,
)
```

The script ends by running five malformed calls through the tools, to show which class each belongs to:

```text
What strict mode would prevent, and what it cannot:
  wrong enum value         -> error: invalid arguments, nothing was done. reason: got 'opened'; must be one of 'changed_mind', 'defective', 'wrong_i
  extra argument           -> error: unknown argument(s): include_history; expected order_id
  missing argument         -> error: missing required argument(s): reason
  valid shape, wrong item  -> error: order A-1003 has no item with sku 'SPK-21'. Its items are: SPK-12 (Bluetooth speaker). Nothing was refunded.
  valid shape, too short   -> error: invalid arguments, nothing was done. address: got 'Denver'. Expected: Full new delivery address on one line: st
```

Strict mode removes the first three. It cannot remove the last two, and it would not have saved the REST refund: with strict mode the model could not have sent `58.22` to an integer field, and would have sent `58` one step sooner. A schema guarantees shape, never meaning.

Three practical notes. The first request with a new schema is slower, because the provider compiles the schema into a grammar and caches it. If the model's output is cut off by the token limit or the model declines the request, the arguments may be incomplete, so check the stop reason before running anything. And several current Claude models, Claude Opus 5.5 among them, reject the option that forces the model to call a particular tool; there you ask for the tool in the prompt and use strict mode to keep the arguments valid.

What Pydantic replaces in the plain-Python version is the hand-written schema dictionary and the hand-written checks; what strict mode adds is a guarantee on the provider's side that no code of yours can give. Alternatives to Pydantic for the same job include plain `jsonschema` validation and, in TypeScript, Zod. The strict-mode code in this section was written from the documentation and was not executed against a provider for this book; `to_strict` and the five validation cases were run and their output is shown. Sources, checked on 1 December 2026: Anthropic, <https://platform.claude.com/docs/en/build-with-claude/structured-outputs>; OpenAI, <https://developers.openai.com/api/docs/guides/function-calling>.

## How many tools is too many

Every tool costs tokens on every call and adds one more option the model can pick wrongly. Both providers publish guidance, and it is of the same order: OpenAI's function-calling guide suggests aiming for fewer than 20 functions available at the start of a turn, as a soft limit, and Anthropic's tool search documentation says the model's ability to pick the right tool degrades past 30 to 50 tools (both checked 1 December 2026). Treat these as starting points and measure on your own tasks.

Before reaching for anything clever, cut:

- **Merge** tools that are always called together. If every run calls A then B, the agent wanted one tool.
- **Remove** tools that no transcript uses. Log tool calls for a few weeks and delete from the bottom of the list.
- **Split by agent.** A refunds agent does not need marketing tools. Give each agent, or each stage of a workflow, only the tools for its job. This is also a security control (chapter 15).
- **Move rarely used detail** out of descriptions and into the result of a first call.

When the set is still large, typically because the agent is connected to several systems, use **tool search**, also called deferred loading: the model starts with a few tools plus one tool that searches the rest, and tool specifications enter the conversation only when a search finds them. `ch03/tool_search.py` shows the idea with Helpline's seven tools plus forty from four other teams.

```text
$ python -m ch03.tool_search
Helpline's own tools:  7 tools, about  1243 tokens of specification
with four other teams: 47 tools, about  4994 tokens, sent on every model call

All 47 tools loaded up front:
...
stop: final | model calls: 3 | tool calls: 2 | tokens in/out: 15583/53

Four tools loaded, the rest found by search:
task: My order A-1002 was supposed to be here by now. Can you see where the parcel actually is?
   1  get_order(order_id='A-1002')
       -> {"order_id": "A-1002", "status": "shipped", "delivered_on": null, "days_since_delivery": null, "return_window_open": false, "it...
   2  search_tools(query='track shipment parcel carrier')
       -> {"loaded": [{"name": "logistics_track_shipment", "description": "Carrier tracking events for an order's shipment."}, {"name": "...
   3  logistics_track_shipment(id='A-1002')
       -> {"ok": true}
final: Order A-1002 has shipped and is with the carrier. I've checked the tracking and it is still in transit; standard shipping takes...
stop: final | model calls: 4 | tool calls: 3 | tokens in/out: 4727/66
tools visible at each model call: [5, 5, 8, 8]
input tokens: 15583 -> 4727 (70% fewer), for one extra tool call
```

The local version is a keyword match and a loop that lets the tool list grow between model calls. Tools are only ever added, never removed or reordered, which keeps the start of the prompt identical from call to call (chapter 7 explains why that matters for caching). The costs are one extra step, and the risk that the search misses: the description of `search_tools` has to say what kinds of tools exist, or the model will not think to look.

Providers offer this as a built-in. On the Anthropic API you add a tool search tool (`tool_search_tool_bm25_20251119` for natural-language queries, or a regex variant) to `tools` and mark the others `"defer_loading": True`; you still send every definition, and the API keeps deferred ones out of the model's context until a search returns them. Its documentation suggests keeping the three to five most used tools non-deferred and considers tool search worthwhile from about ten tools or 10,000 tokens of definitions. OpenAI's Responses API has a `tool_search` tool with the same `defer_loading` flag. (Source: <https://platform.claude.com/docs/en/agents-and-tools/tool-use/tool-search-tool>, checked 1 December 2026; not executed for this book.)

## Testing tools by reading transcripts

You find tool problems the way this chapter did: run realistic tasks and read what happened. The loop is short.

1. Collect 10 to 20 real requests, including awkward ones: a missing order id, a wrong format, a request the policy forbids.
2. Run them and read every transcript. Do not read only the final answers; the refund transcript's final answer was fine.
3. For each wasted or wrong step, ask what in the tool set invited it: a vague description, a missing lookup, an unhelpful error, an oversized result.
4. Fix the tool, not the prompt. A sentence in the system prompt saying "amounts are in cents" helps until the day the model overlooks it. A tool that takes no amount cannot be given a wrong one.
5. Re-run, and keep the tasks as regression tests with a check on the resulting state.

Three signals are worth counting across runs: tool calls per task, error results per task, and tokens of tool results per task. Rising numbers after a change mean the change made the tools harder to use. Solution 4 automates the reading with a small linter that flags errors containing no instruction, results over a size limit, the same tool called repeatedly, and dollar amounts in the final answer that appear in no tool result. It reports 19 findings on the REST transcripts and none on the redesigned ones.

The tools themselves are ordinary functions, so they also get ordinary unit tests: `python -m pytest ch03 -q` runs twelve, covering the error messages, the refund arithmetic, idempotency and the four end-to-end outcomes. Book 5 of this series covers evaluating agents at scale.

## Common mistakes

- **Wrapping the API one-to-one.** It is the fastest tool set to build and the hardest for a model to use. Design from the agent's intents.
- **Descriptions written for the author.** "POST /refunds" is a complete thought only to someone who knows the system. Write for a reader with no other source.
- **Internal identifiers as inputs.** If the user cannot supply it and no tool returns it, the model will make one up.
- **Asking the model for a value code can compute.** Amounts, dates, totals and conversions belong in the tool.
- **Returning the whole record.** Every extra field is paid for on every later step and hides the fields that matter.
- **Errors without instructions.** A status code makes the model guess; guesses that happen to pass validation are the dangerous ones.
- **Treating a 200 as success.** An API that ignores unknown fields will accept a wrong call. A write tool should confirm the new state in its result.
- **Write tools that are not safe to repeat.** Agents retry. Assume every write will be called twice.
- **Relying on strict mode for correctness.** It guarantees the shape of the arguments and nothing about whether they are the right ones.
- **Fixing tool problems in the system prompt.** Each fix is a sentence the model may overlook; a fix in the tool removes the possibility of the mistake.
- **Adding tools without removing any.** Review the list as you would review dependencies.

## Summary

The model uses tools from their specifications alone, so names, descriptions and schemas are prompt text and should be written and tested as such. Design one tool per intent, in the task's vocabulary, with few parameters, enums for closed sets, identifiers the user actually has, and no values the model must compute. Return only what the next decision needs, with stable identifiers, derived fields that replace reasoning, and explicit pagination and truncation. Write errors that say what was wrong, what state things are in and what to do next. Mark write tools, keep them separate from read tools, and make them idempotent. Validate arguments with Pydantic and turn validation failures into instructions; add the provider's strict mode to rule out malformed calls, knowing that it checks shape and not meaning. Keep the tool list small by merging, removing and splitting, and use tool search when it must be large. Find problems by reading transcripts and checking the state the run left behind.

In Helpline's case the redesign cut four tasks from 21 tool calls to 9 and from two wrong outcomes to none, with the same loop, the same system prompt and the same scripted model behaviour.

## Terms introduced

- **tool description**: the plain-language text in a tool specification that tells the model what the tool does, when to use it and what it returns.
- **tool schema**: the JSON Schema in a tool specification that defines the tool's arguments, including a description of each one.
- **idempotent**: describes an operation that has the same effect whether it is performed once or several times.
- **side effect**: any change a tool makes outside the conversation, such as moving money, updating a record or sending a message.
- **read tool**: a tool with no side effects, which only returns information.
- **write tool**: a tool with side effects, which changes something in a system outside the conversation.
- **recoverable error**: a tool result that reports a failure in a way the model can act on, saying what was wrong, what state things are in and what to do next.
- **strict mode**: a provider option that constrains the model's output so that the arguments of a tool call always match the tool's schema.
- **tool search**: loading tool specifications into the conversation on demand, through a tool that searches a larger catalogue, instead of sending all of them on every call.

## Interview questions

**1. You are given an internal REST API with 40 endpoints and asked to make it available to an agent. How do you approach it?**

I would not expose the 40 endpoints. I would start from the tasks the agent must complete, list the intents behind them, and write one tool per intent, each wrapping whatever endpoints and logic it needs. Inputs use identifiers the user has; outputs are trimmed to what the next decision needs. Then I would run realistic tasks, read the transcripts and adjust. I would expect to end with far fewer than 40 tools.

**2. What makes a good tool description?**

It tells a reader with no other documentation what the tool does, when to use it and when to use something else, what it returns, and what limits or side effects it has. Argument descriptions give the format with an example. It is prompt text, so it is versioned and tested like the system prompt.

**3. An agent keeps passing a wrong value to a tool. What are your options, in the order you would try them?**

First, see whether the argument can be removed: can the tool compute the value or accept what the user actually supplied? Second, constrain it with an enum or a clearer format and description. Third, improve the error so one retry fixes it. Fourth, turn on strict mode if the problem is the shape of the arguments. A line in the system prompt is the last resort, because it leaves the mistake possible.

**4. What does strict tool use guarantee, and what does it not?**

It guarantees that tool arguments parse and match the schema: required fields present, no extra fields, declared types, enum values from the list. It does not guarantee the values are correct, it supports only a subset of JSON Schema so some constraints must still be checked in code, and the guarantee does not hold if generation is cut off or refused. I would still validate with something like Pydantic and check business rules in the tool.

**5. Why must write tools be idempotent in an agent system, and how do you make a refund idempotent?**

Calls get repeated: timeouts hide successes, retry logic fires, and the model itself may call again. A non-idempotent refund then pays twice. I would give each logical refund a key, for example order and item or a client-generated idempotency key, store it with a unique constraint, and return the original result on a repeat. If a payment provider is involved, I would pass the key through to it.

**6. How should a tool report an error to the model?**

As a normal tool result marked as an error, in plain language: what was wrong with which argument, what would be valid, whether anything was changed, and what to do next. No bare status codes or stack traces, and no internal details the model might repeat to a user. The aim is that the model's next call is correct.

**7. Your agent has 120 tools from six systems and picks the wrong one too often. What do you do?**

Measure which tools are actually used and remove or merge the rest. Split the work so each agent or stage sees only its own tools. Namespace the names by system. If one agent really needs access to all of them, use tool search: keep the handful of common tools loaded and let the model find the others on demand, which also cuts the tokens sent on every call. Then check selection accuracy again on a fixed set of tasks.

**8. How do you test a tool set?**

Unit-test each tool as a function, including its error messages. Then run realistic tasks end to end and read the transcripts, counting tool calls, errors and result tokens per task, and assert on the state the run left behind, not on the final text. Keep those tasks as regression tests and re-run them when a description, schema or model changes.

## Exercises

Solutions are in `code/ch03/solutions/`. Run them from `code/`, for example `python -m ch03.solutions.ex1_check_warranty`.

1. **A new read tool.** Add `check_warranty` to the redesigned set: given an order id, a SKU and whether the problem is a defect or accidental damage, say whether the 12-month warranty covers it and what the agent should do next. Use a Pydantic model for the arguments, start the description with `Read-only.`, and write a recoverable error for each way the call can fail. Solution: `ex1_check_warranty.py`.

2. **Pagination.** A business customer has 60 orders. Write a `find_orders` that returns at most `limit` orders, newest first, with the total, a cursor for the next page and an optional status filter. Print the estimated tokens of the full list and of the first page. Solution: `ex2_pagination.py`.

3. **Strict schemas for nested models.** Change `change_address` to take a structured `Address` (street, city, region, country, optional delivery note). Extend `to_strict` so it applies the strict rules to nested objects and reports every dropped constraint with its path. Solution: `ex3_strict_nested.py`.

4. **A transcript linter.** Write `audit(run)` that reads a `Run` and flags: error results that contain no instruction, results over 150 tokens, the same tool called twice in a row, and dollar amounts in the final answer that no tool result contains. Run it over all four tasks with both tool sets. Solution: `ex4_audit.py`.
