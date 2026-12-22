# Chapter 1: What an agent is, and when a workflow is the better choice

**What you will learn**

- What a language model is, in the five terms you need for the rest of the book: LLM, prompt, token, context window and system prompt.
- Why a model that only produces text can still "do" things, and what a tool call is.
- The difference between a workflow and an agent, stated as one question: who decides the next step, your code or the model.
- The five common workflow patterns, and what each one looks like in a few lines of Python.
- What an agent costs in latency, money and reliability, including the arithmetic of compounding error.
- A checklist for deciding whether a task needs an agent at all.

This book is about agents: systems in which a language model decides which steps to take. Before building one, you need to be able to say what an agent is in one sentence, and you need to know when not to build one. Many tasks that get called "agentic" are done better, more cheaply and more reliably by ordinary code that calls a model once or twice.

The chapter builds the same support assistant three ways, from the least machinery to the most, and then compares them. All code is in `code/ch01/` and runs offline from the `code/` folder.

## What a language model is

A **large language model (LLM)** is a program that takes text in and produces text out. It was trained on a very large amount of text to predict what comes next, and the result is a system that can follow instructions, answer questions, summarise and write code. For this book you can treat it as a remote function, called over HTTP, with one unusual property: its output is not fully predictable, and it can be wrong while sounding confident.

The text you send is the **prompt**. It is everything the model sees for this call: your instructions, any documents you include, the conversation so far and the user's latest message.

The model does not read characters or words. It reads **tokens**, which are chunks of text that are usually a short word or a piece of a longer one. A common rule of thumb for English is about four characters per token, so this paragraph is roughly 125 tokens. Tokens matter because they are the unit of everything you pay for and every limit you hit: providers charge per token sent in (input tokens) and per token generated (output tokens), and output tokens cost several times more than input tokens.

The **context window** is the maximum number of tokens the model can take in for one call, prompt and reply together. Current models have large windows; the Claude models this book's live mode uses accept up to 1 million tokens (Anthropic's model table, checked November 2026). A large window does not mean you should fill it. Chapter 7 is about why.

Most APIs split the prompt into two parts. The **system prompt** is the standing instruction from you, the developer: who the model is, what rules it follows, what it may and may not do. The messages are the conversation: what the user said and what the model replied. The model gives the system prompt more authority than anything a user types.

One more fact shapes everything in this book: the model keeps no memory between calls. Each call starts from nothing but the prompt you send. Chapter 2 shows what that means for a conversation.

### The model interface in this book

Every example talks to a model through one small interface in `code/common/llm.py`:

```python
reply = model.chat(messages, system="...", tools=[...])
reply.text          # the text the model wrote
reply.tool_calls    # requests to run tools (explained below)
reply.input_tokens, reply.output_tokens
reply.stop_reason   # why the model stopped writing
```

The examples run against a `ScriptedModel`: a stand-in whose replies are programmed in Python. It needs no account and no network, and it prints the same output every time, so what you see in the book is what you get when you run the code. Its token counts are estimates (characters divided by four). A real model would word its answers differently on each run, would sometimes take a different route through a task, and would sometimes make mistakes the script does not. Set `AIBOOK_LIVE=1` to run the same code against a real model.

## Case: Helpline has three jobs

Helpline is the support assistant for an online electronics shop. The team has looked at a month of incoming messages and sorted them into three kinds:

1. **Policy questions.** "Do you ship to Germany?" The answer is in the shop's policy text and does not depend on any order.
2. **Standard returns.** "I'd like to return the speaker from order A-1003." The steps are the same every time: find the order, check the return window, work out the amount, refund or hand over to a person.
3. **Everything else.** Complaints that mix several problems, mention no order number, or need something the first two do not cover.

The team's first instinct is to build one agent for all three. This chapter builds each job with the smallest design that does it, and the numbers at the end show why that instinct is expensive.

### Job 1: one model call

A policy question needs no steps at all. Put the policy in the system prompt, send the question, return the answer. From `ch01/job1_one_call.py`:

```python
SYSTEM = (
    "You are Helpline, the support assistant for an online electronics shop.\n"
    "Answer the customer's question using only the policy below. "
    "If the policy does not cover it, say you do not know.\n\n"
    "<policy>\n" + "\n".join(POLICY.values()) + "\n</policy>"
)

def answer_policy_question(model, question: str) -> Reply:
    return model.chat([user(question)], system=SYSTEM)
```

```text
$ python -m ch01.job1_one_call
Q: Can I return headphones I've already opened?
A: Yes. You can return an item within 30 days of delivery. Because it has been opened, a 15% restocking fee is taken off the refund. The refund arrives within 5 business days.
   tokens in/out: 229/43  stop_reason: end_turn

Q: Do you ship to Germany?
A: No, sorry. We ship to the US and Canada only.
   tokens in/out: 224/11  stop_reason: end_turn

Q: Do you price-match other shops?
A: I do not know. The shop's policy does not cover that.
   tokens in/out: 226/13  stop_reason: end_turn
```

About 230 tokens in, a few dozen out, one network call. The whole policy fits in the prompt, so there is nothing to look up and nothing to decide. This is the baseline to beat: whenever one call can do the job, it is the fastest, cheapest and easiest design to test.

## The model only writes text

Job 1 could be done with text alone. Job 2 cannot: a refund has to actually happen in the shop's payment system, and the model cannot make that happen. A model has no network access, no database connection and no hands. It receives tokens and emits tokens.

So when people say a model "looked up an order" or "issued a refund", this is what took place:

1. Your code told the model, in the prompt, that a function called `lookup_order` exists, what it does and what arguments it takes.
2. The model wrote, as its output, a structured request: call `lookup_order` with `order_id` set to `"A-1003"`.
3. Your code read that request, ran the real function, and sent the result back to the model as more text.

A **tool** is a function in your code that you describe to the model so that it can ask for it. A **tool call** is the model's request to run one tool with particular arguments. The model asks; your code acts. Every provider's API supports this directly: you pass a list of tool descriptions with the request, and the reply can contain tool calls alongside or instead of text.

This split is the most useful fact in agent engineering, because it tells you where control sits. The model can ask for anything. Whether the thing happens is decided by code you wrote: you can validate the arguments, check permissions, require a person's approval or refuse. Chapters 12 and 15 build on exactly this.

In the book's interface a tool call looks like this:

```python
ToolCall(name="lookup_order", args={"order_id": "A-1003"}, id="call_1")
```

Chapter 2 builds the full round trip by hand. For now, tools matter because they make the next question possible: once a model can ask for actions, who decides which actions happen, and in what order?

## Workflows: your code decides the steps

A **workflow** is a system in which model calls and tool calls are arranged by your code along a path you wrote in advance. The model fills in the parts that need language understanding. The control flow (what happens first, what happens next, when to stop) is ordinary Python.

A standard return is a good fit, because the steps are known:

1. Read the customer's message and pull out the order id and the item. Free text in, two fields out: a model call.
2. Look the order up and apply the policy. Dates, prices and percentages: code.
3. Refund, escalate to a person, or decline. A function call chosen by an `if`: code.
4. Write the reply to the customer. Facts in, friendly text out: a model call.

From `ch01/job2_workflow.py`, the whole control flow:

```python
def process_return(model, world: HelplineWorld, message: str) -> Outcome:
    counted = Counter(model)
    fields = extract(counted, message)
    if not fields.get("order_id"):
        facts = {"decision": "need_info", "ask": "your order number (it looks like A-1234)"}
    else:
        facts = act(world, decide(world, fields["order_id"], fields.get("item")))
    reply = write_reply(counted, message, facts)
    return Outcome(facts["decision"], reply, counted.calls, counted.tokens)
```

The first model call does extraction, and its prompt asks for JSON so that code can read the answer:

```python
EXTRACT_SYSTEM = (
    "Extract the order id and the item the customer wants to return. "
    'Reply with JSON only: {"order_id": string or null, "item": string or null}. '
    "Order ids look like A-1234."
)

def extract(model, message: str) -> dict:
    """Step 1 (model): free text in, two fields out."""
    reply = model.chat([user(message)], system=EXTRACT_SYSTEM)
    try:
        return json.loads(reply.text)
    except json.JSONDecodeError:
        return {"order_id": None, "item": None}
```

The policy lives in code, where it can be unit-tested and where it cannot be talked out of its rules:

```python
    days = order["days_since_delivery"]
    if order["status"] != "delivered" or days is None:
        return {**facts, "decision": "declined", "why": f"the order is {order['status']}, not delivered"}
    if days > RETURN_WINDOW_DAYS:
        return {**facts, "decision": "declined", "why": f"it was delivered {days} days ago and the return window is {RETURN_WINDOW_DAYS} days"}
    amount = round(item["price"] * (1 - RESTOCKING_FEE), 2) if item["opened"] else item["price"]
    if amount > REFUND_LIMIT:
        return {**facts, "decision": "escalated", "amount": amount}
    return {**facts, "decision": "refunded", "amount": amount}
```

Four messages go through it:

```text
$ python -m ch01.job2_workflow
customer: I'd like to return the speaker from order A-1003. I've used it a few times.
decision: refunded   (model calls: 2, tokens: 211)
reply:    I've refunded $58.23 for the bluetooth speaker on order A-1003. That is the price less the 15% restocking fee for opened items. It will reach you within 5 business days.

customer: Please take back the monitor from A-1007, I haven't even opened the box.
decision: escalated   (model calls: 2, tokens: 193)
reply:    Your return of the 27-inch monitor is accepted. A refund of $329.00 needs sign-off from a colleague, so I've passed it on (ticket ESC-001).

customer: I want to return the headphones from order A-1006.
decision: declined   (model calls: 2, tokens: 193)
reply:    I'm sorry, I can't accept a return of the noise-cancelling headphones: it was delivered 43 days ago and the return window is 30 days.

customer: I want to send back the keyboard I bought.
decision: need_info   (model calls: 2, tokens: 145)
reply:    I can help with that. Could you tell me your order number (it looks like A-1234)?

refunds issued: [('A-1003', 58.23)]
escalations:    ['A-1007']
```

Every message costs exactly two model calls and about 200 tokens, whatever the outcome. The $329 monitor is escalated because an `if` statement says so; no prompt wording can change that. If the refund amount is ever wrong, the bug is in ten lines of Python with a stack trace.

The weakness is in the last case and beyond it. The workflow handles what its author foresaw. A customer who gives no order number gets a polite question. A customer who wants two things at once, or something that is not a return, gets nothing useful, because there is no branch for it.

## The common workflow patterns

Workflows come in a small number of shapes. The names below were popularised by Anthropic's essay "Building effective agents" (December 2024) and are now standard vocabulary, so you should recognise them in a design discussion.

**Prompt chaining** is a fixed sequence of model calls in which each call's output feeds the next, with code in between. Job 2 is a chain: extract, then (after code has decided) write the reply. Use it when a task splits cleanly into stages. Each stage gets a short, focused prompt, and you can check the output between stages.

**Routing** is one model call that classifies the input, followed by code that sends it down one of several paths. Helpline's front door is a router, in `ch01/route.py`:

```python
ROUTES = ["policy_question", "return", "other"]

def classify(model, message: str) -> str:
    label = model.chat([user(message)], system=CLASSIFY_SYSTEM).text.strip()
    return label if label in ROUTES else "other"  # never trust the format
```

Routing lets each path have its own prompt, tools and even model: a small, cheap model can classify, and only the hard cases reach an expensive one.

**Parallelisation** is several independent model calls made at the same time, with code combining the results. Two uses are common: splitting work into parts that do not depend on each other, and running the same check several times or from several angles and combining the verdicts.

**Orchestrator–workers** is one model call that decides how to split this particular input into sub-tasks, then one worker call per sub-task, then a call that combines the answers. It differs from parallelisation in that the sub-tasks are not known in advance: the orchestrator call chooses them. Your code still runs the fan-out and the merge.

**Evaluator–optimiser** is a loop of two calls: one produces a draft, the other reviews it against stated criteria, and the draft is revised until the review passes or a round limit is reached. It works when you can state clear criteria and when feedback demonstrably improves the draft.

The last three, each in a few lines, from `ch01/patterns.py`:

```python
def parallel_checks(model, draft: str) -> dict[str, str]:
    """Parallelisation: independent calls on the same input, run at the same time."""
    checks = {"policy": POLICY_CHECK, "tone": TONE_CHECK}
    with ThreadPoolExecutor() as pool:
        futures = {name: pool.submit(model.chat, [user(draft)], system) for name, system in checks.items()}
    return {name: f.result().text for name, f in futures.items()}


def orchestrator_workers(model, message: str) -> str:
    """Orchestrator-workers: one call decides the sub-tasks, one call per sub-task, one call to combine."""
    subtasks = json.loads(model.chat([user(message)], system=SPLIT).text)
    answers = [model.chat([user(task)], system=WORKER).text for task in subtasks]
    return model.chat([user("\n".join(answers))], system=COMBINE).text


def evaluator_optimiser(model, message: str, max_rounds: int = 3) -> tuple[str, int]:
    """Evaluator-optimiser: draft, review, revise, until the review passes or rounds run out."""
    draft = model.chat([user(message)], system=DRAFT).text
    for round_no in range(1, max_rounds + 1):
        verdict = model.chat([user(draft)], system=POLICY_CHECK).text
        if verdict.startswith("PASS"):
            return draft, round_no
        draft = model.chat([user(f"Draft: {draft}\nFeedback: {verdict}")], system=REVISE).text
    return draft, max_rounds
```

```text
$ python -m ch01.patterns
parallelisation: {'policy': 'FAIL: opened items have a 15% restocking fee, so the refund is not in full.', 'tone': 'PASS'}
orchestrator-workers: Yes, within 30 days of delivery, less a 15% restocking fee. Express shipping takes 1-2 business days.
evaluator-optimiser: passed review in round 2: You can return the opened speaker within 30 days. We will refund the price less a 15% restocking fee.
model calls in total: 10
```

Look at what all five have in common. In every one, you can read the Python and say how many model calls can happen and in what order. The orchestrator chooses the sub-tasks and the evaluator chooses when the draft is good enough, so the model has some influence on the path, but the `for` loop, the round limit and the merge are yours. That is the property that makes workflows predictable, and it is the property an agent gives up.

## Agents: the model decides the steps

An **agent** is a model in a loop that chooses its own next step. You give it a goal and a set of tools. It asks for a tool, your code runs it and returns the result, the model reads the result and decides what to do next, and this repeats until the model decides it is finished and answers in text. That repeat is the **agent loop**, and it is short enough to state in full:

```python
while True:
    reply = model.chat(messages, system=system, tools=tools)
    if not reply.tool_calls:
        return reply.text            # the model decided it is done
    for call in reply.tool_calls:
        result = run_the_tool(call)  # your code acts
        messages.append(result)      # the model reads this next turn
```

Nothing in that loop mentions orders, refunds or addresses. The sequence of steps is not in your code at all. It is produced by the model, one step at a time, from what it has seen so far. That is the definition to carry into an interview: in a workflow your code decides the control flow; in an agent the model does.

### Job 3: an open-ended complaint

Here is a message the returns workflow cannot handle:

> I'm really not happy. The webcam you sent me is blurry and I don't want it any more; yes, I've opened it. And I've moved since I ordered the keyboard, which you still haven't shipped, so that has to go to 5 Lake Street, Boulder, CO instead. My account email is lin@example.com.

There is no order number, there are two requests, and one of them is not a return. Handling it as a workflow would mean writing a branch for "return plus address change, order ids unknown", and then another for the next combination a customer invents.

The agent version gives the model Helpline's seven tools and its rules, and lets it work. `run_agent` is the loop above with error handling and record-keeping; it lives in `code/agentkit/` and chapter 2 builds it line by line. Here it is a black box. From `ch01/job3_agent.py`:

```python
def handle(model, world: HelplineWorld, message: str) -> Run:
    return run_agent(model, world.tools(), message, system=SYSTEM_PROMPT)
```

```text
$ python -m ch01.job3_agent
task: I'm really not happy. The webcam you sent me is blurry and I don't want it any more; yes, I've opened it. A...
   1  list_orders(customer_email='lin@example.com')
       -> [{"id": "A-1004", "status": "processing", "total": 89.0, "items": ["Mechanical keyboard"]}, {"id": "A-1008"...
   2  lookup_order(order_id='A-1008')
       -> {"id": "A-1008", "customer": "lin@example.com", "status": "delivered", "delivered_on": "2026-10-19", "addre...
   3  lookup_order(order_id='A-1004')
       -> {"id": "A-1004", "customer": "lin@example.com", "status": "processing", "delivered_on": null, "address": "3...
   4  get_policy(topic='returns')
       -> Items can be returned within 30 days of delivery. Opened items have a 15% restocking fee. Unopened items ar...
   5  issue_refund(order_id='A-1008', amount=50.15, reason='opened webcam returned within 30 days, 15% restocking fee')
       -> {"ok": true, "refund_id": "R-0001", "order_id": "A-1008", "amount": 50.15, "reason": "opened webcam returne...
   6  update_address(order_id='A-1004', address='5 Lake Street, Boulder, CO')
       -> {"ok": true, "order_id": "A-1004", "address": "5 Lake Street, Boulder, CO"}
final: I'm sorry about the webcam. I've refunded $50.15 for it: the $59.00 price less the 15% restocking fee for o...
stop: final | model calls: 7 | tool calls: 6 | tokens in/out: 6186/153

refunds issued:  [('A-1008', 50.15)]
A-1004 address:  5 Lake Street, Boulder, CO
```

Six tool calls, chosen one at a time: find the customer's orders, read both, check the policy, refund the webcam at its price less 15%, change the address on the order that has not shipped. A different complaint would produce a different sequence from the same seven tools and the same code (exercise 3 runs one where nothing is refunded and two cases go to a person).

Remember that this model is scripted, so it took the right path because the script says so. A live model usually finds a path like this one. It also sometimes refunds the order total instead of the item price, forgets the restocking fee, or skips the lookup and acts on what the customer claimed. Notice too what the system prompt's rule "refunds over $200 must be escalated" is here: a sentence the model is asked to follow. In the workflow the same rule was an `if`.

## Autonomy is a spectrum

"Workflow or agent" sounds like a binary choice. In practice systems sit along a line, and **autonomy** is the name for how much of the control flow you hand to the model:

1. **One call.** The model writes text. Code does everything else. (Job 1.)
2. **A fixed chain.** Several calls in an order your code fixes. (Job 2.)
3. **A router.** The model picks one of your predefined paths.
4. **Orchestrator–workers, evaluator–optimiser.** The model picks sub-tasks or decides when to stop, inside a structure your code owns.
5. **An agent with limits.** The model picks every step, within a tool set, a step limit and approval rules you set. (Job 3.)
6. **A long-running agent.** The same, over hours, with planning, memory and other agents under it. (Chapters 5 to 11.)

Two things follow. First, you can mix levels: a router whose "other" branch is an agent, or an agent one of whose tools is a workflow. Second, autonomy is something you grant in steps. A sound default is to start at the lowest level that does the job and move up only when you can point at the cases the current level fails.

Real products also blur the line from the other side. Even a highly autonomous agent runs inside limits set in code: which tools exist, how many steps it may take, which actions need a person. "The model decides" always means "the model decides, within what your code allows".

## What an agent costs

Run the same two messages through both designs. From `ch01/compare.py`:

```text
$ python -m ch01.compare
standard return: I'd like to return the speaker from order A-1003. I've used ...
  workflow  model calls: 2   tokens:   211   refunded; refunds [58.23]
  agent     model calls: 4   tokens:  2961   final; refunds [58.23]; address unchanged

complaint: I'm really not happy. The webcam you sent me is blurry and I...
  workflow  model calls: 2   tokens:   263   need_info; refunds []
  agent     model calls: 7   tokens:  6339   final; refunds [50.15]; address changed
```

These are the book's own illustrative numbers, from a scripted model with estimated token counts. The ratios are what to look at. Both designs refund the speaker correctly, and the agent uses twice the model calls and 14 times the tokens to do it. On the complaint the workflow is cheap and useless; the agent solves it for 6,339 tokens.

There are three separate costs.

**Latency.** Model calls are slow compared with anything else in your stack: seconds each, not milliseconds. An agent makes them one after another, because each step depends on the previous result. Seven calls take roughly seven times as long as one. The workflow's two calls are a known, fixed wait; the agent's wait depends on how many steps the model chooses to take.

**Money.** Look at why the agent used 14 times the tokens for four calls instead of two. Each call re-sends everything: the system prompt, the descriptions of all seven tools and the whole conversation so far, including every earlier tool result. The input grows with each step, so the total grows faster than the step count. Chapter 2 shows the mechanism and chapter 7 shows how to contain it.

**Reliability.** This is the cost that surprises people. Suppose each step of a run (choosing the right tool, passing the right arguments, reading the result correctly) goes right 95% of the time. A run succeeds only if every step does. If the steps are independent, the chance of a clean run is the per-step rate raised to the power of the number of steps:

```python
def run_success(per_step: float, steps: int) -> float:
    """If each step succeeds independently with probability `per_step`."""
    return per_step**steps
```

```text
$ python -m ch01.compounding
per-step      1 steps   3 steps   5 steps  10 steps  20 steps  50 steps
   99%           99%       97%       95%       90%       82%       61% 
   95%           95%       86%       77%       60%       36%        8% 
   90%           90%       73%       59%       35%       12%        1% 
   80%           80%       51%       33%       11%        1%        0% 
```

This is **compounding error**. A model that is right 95% of the time per step sounds reliable, and it completes a 10-step task cleanly 60% of the time and a 20-step task 36% of the time. To finish 10-step tasks 90% of the time you need each step to be right 99% of the time.

The formula is a simplification in both directions, and it helps to know how. Steps are not independent: one wrong lookup early on poisons everything after it. And not every error is fatal: an agent that gets an error message back from a tool can read it and try again, which a fixed pipeline cannot. Much of this book is about moving the real curve above the naive one: tools that return errors the model can act on (chapter 3), verification steps (chapter 5), checkpoints (chapter 10) and human approval for the steps that cannot be undone (chapter 12). The arithmetic still gives the right instinct. Every step you add is another chance to fail, so a design with fewer steps is more reliable before any other work is done.

## When an agent is the right choice

An agent earns those costs when three things are true.

**The steps cannot be known in advance.** If you can draw the flowchart, write the flowchart. An agent is for tasks where the path depends on what is found along the way: the complaint above, a bug whose cause is unknown, a research question where each source suggests the next.

**The result can be checked.** The agent's work must be verifiable by something other than the agent: tests that pass, a refund record that matches policy, a person who reviews the output. Without a check, you cannot tell a run that succeeded from one that only reads as if it did.

**Errors are tolerable or recoverable.** Some runs will go wrong. That has to be acceptable: either because mistakes are cheap, or because the dangerous actions are gated so that a mistake is caught before it lands.

A fourth, practical condition: the task must be worth the cost. An agent that saves a person twenty minutes can spend a few thousand tokens. One that answers "do you ship to Germany" cannot justify them.

That gives a checklist to run before building anything.

1. Can one model call do it, with the right text in the prompt? Then use one call.
2. Can you write down the steps? Then build a workflow, using the patterns above.
3. Do the steps genuinely vary from case to case in ways you cannot enumerate? If not, go back to 2.
4. Can each run's outcome be verified by code or by a person?
5. What is the worst action the agent could take, and what stops it? If the answer is "the prompt tells it not to", the design is not finished.
6. Is the value per task higher than the cost in latency and tokens?
7. Could the unpredictable part be confined to one branch, with a workflow around it?

If you reach the end with "yes" to 3 through 6, build an agent. Item 7 usually applies even then.

### Case: what Helpline builds

Helpline's team applies item 7. The front door is the router, and only the messages that fit neither simple path reach the agent:

```text
$ python -m ch01.route
customer: Do you ship to Germany?
  route: policy_question   model calls: 2
  reply: No, sorry. We ship to the US and Canada only.

customer: I'd like to return the speaker from order A-1003. I've used it a few t...
  route: return   model calls: 3
  reply: I've refunded $58.23 for the bluetooth speaker on order A-1003. That is the price less the 15% restocking fee ...

customer: I'm really not happy. The webcam you sent me is blurry and I don't wan...
  route: other   model calls: 8
  reply: I'm sorry about the webcam. I've refunded $50.15 for it: the $59.00 price less the 15% restocking fee for open...
```

Each route pays one extra call for classification. In exchange, policy questions cost 2 calls and returns cost 3, and the 8-call agent runs only when nothing simpler will do. If, say, 70% of messages are policy questions, 20% are standard returns and 10% are everything else (an illustrative split), the average message costs 0.7 × 2 + 0.2 × 3 + 0.1 × 8 = 2.8 model calls. Sending everything to the agent would cost 4 calls for a standard return, at 14 times the tokens of the workflow, and would put a loop that can issue refunds in front of every "do you ship to Germany".

The design has its own risk: a misrouted message. A complaint classified as a policy question gets a policy answer. The usual mitigation is to make the safe route the default (anything the classifier is unsure of goes to "other") and to measure the classifier on labelled examples, which Book 5 covers.

## Tool walkthrough: the Anthropic Messages API

The book's `Reply` and `ToolCall` hide a provider's request and response. Here is one tool round trip with nothing hidden, against Anthropic's Messages API, so that you have seen the real shapes once. The code is in `ch01/anthropic_round_trip.py`. It was written from the Claude API reference files bundled with Anthropic's `claude-api` skill (model table cached 3 November 2026) and checked against the documented example at https://platform.claude.com/docs/en/agents-and-tools/tool-use/overview on 1 December 2026. It needs an account and calls a real model, so it was not executed for this book.

The request carries the model name, an output limit, the system prompt, the tool list and the messages:

```python
client = anthropic.Anthropic()  # reads credentials from the environment

request = {
    "model": "claude-opus-5-5",
    "max_tokens": 16000,
    "system": "You are Helpline, the support agent for an online electronics shop. Look up an order before you state facts about it.",
    "tools": [
        {
            "name": "lookup_order",
            "description": "Get one order: items, status, delivery date, address and total. Order ids look like A-1234.",
            "input_schema": {
                "type": "object",
                "properties": {"order_id": {"type": "string", "description": "The order id, for example A-1234"}},
                "required": ["order_id"],
            },
        }
    ],
    # If the model declines a request for safety reasons, re-run it on another model.
    "betas": ["server-side-fallback-2026-07-01"],
    "fallbacks": "default",
}
messages = [{"role": "user", "content": "Where is my order A-1002?"}]

response = client.beta.messages.create(**request, messages=messages)
```

A tool is three fields: `name`, `description` and `input_schema`, which is a JSON Schema object describing the arguments. That is the same dict the book's `Tool.spec()` returns. The last two request fields are optional; they are the same refusal-fallback setting that `common/llm.py` uses in live mode, and they are the reason the call goes through `client.beta.messages` instead of `client.messages`.

The response's `content` is a list of typed blocks, and its `stop_reason` says why the model stopped. When the model wants a tool, the response has this shape (an illustration of the documented format with a shortened id, not captured output):

```json
{
  "role": "assistant",
  "model": "claude-opus-5-5",
  "content": [
    {"type": "text", "text": "Let me look that up."},
    {"type": "tool_use", "id": "toolu_01A...", "name": "lookup_order", "input": {"order_id": "A-1002"}}
  ],
  "stop_reason": "tool_use",
  "usage": {"input_tokens": 0, "output_tokens": 0}
}
```

The `tool_use` block is the tool call: an `id`, the tool's `name` and the arguments under `input`, already parsed into a dict. The book's `Reply` is this response flattened: text blocks joined into `reply.text`, `tool_use` blocks turned into `reply.tool_calls`, and `usage` and `stop_reason` copied across. The response can hold other block types too. This model reasons before it answers, and that reasoning arrives as `thinking` blocks, which is why the code checks `block.type` and never assumes the first block is text.

Your code runs the tool and sends a second request containing everything so far:

```python
tool_use = next(b for b in response.content if b.type == "tool_use")
result = world.lookup_order(**tool_use.input)

# Request 2: everything so far, plus the result, keyed to the tool_use id.
messages.append({"role": "assistant", "content": response.content})
messages.append(
    {
        "role": "user",
        "content": [{"type": "tool_result", "tool_use_id": tool_use.id, "content": json.dumps(result)}],
    }
)
followup = client.beta.messages.create(**request, messages=messages)
```

Three details are specific to this API. The assistant's turn is appended whole (`response.content`, every block), not just its text. The tool result travels in a message with the role `user`, as a `tool_result` block whose `tool_use_id` matches the `id` of the request it answers. And the second request repeats the system prompt and the tool list, because the API remembers nothing. `followup.stop_reason` is then `end_turn` and its text block holds the answer.

Compared with the plain-Python version, the API replaces nothing in your code: it is the thing `model.chat` calls. What it adds is what the scripted model fakes: a real model's judgement, real token counts in `usage`, and real failure modes. Every major provider offers the same mechanism with different field names; chapter 2 runs the full loop against OpenAI's Responses API, and Google's Gemini API has an equivalent called function calling.

## Common mistakes

- **Building an agent for a task with known steps.** If you can write the flowchart, a workflow is cheaper, faster and testable with ordinary unit tests. Teams reach for an agent because it is the interesting design and then spend months making it as reliable as the `if` statement would have been.
- **Believing the model performs actions.** It writes a request. Code you control decides whether anything happens, and that code is where validation, permissions and approvals belong.
- **Putting business rules only in the prompt.** "Never refund more than $200" in a system prompt is a request. In the workflow it was a condition in code. Where a rule must hold every time, enforce it outside the model.
- **Judging reliability by the per-step rate.** A step that works 95% of the time gives a 10-step task that works 60% of the time. Measure whole runs.
- **Ignoring how cost grows.** Each step re-sends the conversation, so tokens grow faster than the number of steps. A demo with three steps says little about the bill at thirty.
- **No way to check the result.** If nothing but the agent's own final message says the task succeeded, you do not know that it did.
- **Treating the choice as all-or-nothing.** Most production systems are a workflow with an agent in one branch, or an agent whose risky tools are wrapped in fixed checks.

## Summary

A language model turns a prompt into text, token by token, within a context window, and remembers nothing between calls. It cannot act. It can ask for a tool, and your code decides whether to run it.

In a workflow your code fixes the control flow and uses model calls for the steps that need language: chaining, routing, parallelisation, orchestrator–workers and evaluator–optimiser are the common shapes. In an agent the model chooses each step in a loop until it decides it is done. Autonomy is a spectrum between the two, and you can mix levels in one system.

Agents cost more in latency and tokens, and their reliability falls with every step: the per-step success rate to the power of the number of steps. Use one when the steps cannot be known in advance, the result can be verified and errors are tolerable, and confine it to the part of the problem that needs it. Helpline ends up with a router in front of a one-call answer, a returns workflow and an agent for the rest.

## Terms introduced

- **LLM**: a large language model, a program trained on text that takes text in and produces text out.
- **prompt**: all the text sent to the model for one call, including instructions, documents and the conversation so far.
- **token**: the unit of text a model reads and writes, about four characters of English, and the unit you are billed in.
- **context window**: the maximum number of tokens a model can take in for one call, prompt and reply together.
- **system prompt**: the developer's standing instructions to the model, sent separately from the conversation and given more authority than user messages.
- **tool**: a function in your code that you describe to the model so that it can ask for it to be run.
- **tool call**: the model's structured request to run one tool with particular arguments.
- **agent**: a model in a loop that chooses its own next step, using tools, until it decides the task is done.
- **agent loop**: the repeat of calling the model, running the tools it asks for and feeding the results back until it answers in text or a limit is hit.
- **workflow**: a system in which your code fixes the order of model calls and tool calls in advance.
- **prompt chaining**: a workflow in which each model call's output feeds the next call, with code in between.
- **routing**: a workflow in which one model call classifies the input and code sends it down one of several predefined paths.
- **parallelisation**: a workflow in which independent model calls run at the same time and code combines their results.
- **orchestrator–workers**: a workflow in which one model call splits the input into sub-tasks, worker calls handle each, and a final call combines the answers.
- **evaluator–optimiser**: a workflow in which one call drafts, another reviews against criteria, and the draft is revised until it passes or a round limit is reached.
- **autonomy**: how much of the control flow a system hands to the model, from none (one call) to all of it within limits (an agent).
- **compounding error**: the fall in a multi-step run's success rate as steps are added, roughly the per-step success rate to the power of the number of steps.

## Interview questions

**1. What is the difference between a workflow and an agent?**

Who decides the control flow. In a workflow, code I wrote fixes the order of model calls and tool calls, and the model fills in individual steps. In an agent, the model runs in a loop and chooses each next step from what it has seen so far, until it decides it is done. Everything else follows from that: a workflow is predictable in cost and path and limited to the cases I foresaw; an agent handles cases I did not foresee and is harder to predict, test and bound.

**2. A model cannot access our database. How does an agent "look up an order"?**

I describe a `lookup_order` function to the model in the request: name, description and a schema for its arguments. The model's reply contains a structured request to call it with specific arguments. My code runs the real function and sends the result back in the next request. The model only ever writes text; my code does the acting, which is also where I validate arguments and enforce permissions.

**3. Your agent's steps each succeed 95% of the time. How often does a 10-step task succeed?**

About 60%, because 0.95 to the power of 10 is 0.60, assuming independent steps and no recovery. For 20 steps it is 36%. In practice the real figure can be higher, because an agent can read an error and retry, or lower, because an early mistake carries through. The practical conclusions are to measure whole-task success and not per-step accuracy, to keep the number of steps down, and to add verification and recoverable errors so that one bad step is not fatal.

**4. When would you choose a workflow over an agent?**

Whenever I can write down the steps. If the path is known, a workflow gives fixed latency and cost, puts business rules in code where they are testable and cannot be argued with, and fails in ways a stack trace explains. I would only move to an agent for the part of the problem where the steps vary from case to case in ways I cannot enumerate, where the outcome can be verified, and where a wrong run is tolerable or caught by a gate.

**5. Name the common workflow patterns and give a use for one.**

Prompt chaining, routing, parallelisation, orchestrator–workers and evaluator–optimiser. Routing, for example: a cheap model call classifies a support message as a policy question, a standard return or something else, and code sends it to a one-call answer, a fixed returns workflow or an agent. Easy messages stay cheap, and each path gets its own prompt and tools.

**6. Why does an agent cost more than the number of steps suggests?**

Because the API is stateless, every model call re-sends the system prompt, the tool descriptions and the entire conversation so far, including earlier tool results. Input tokens per call grow as the run goes on, so total tokens grow faster than linearly in the number of steps. In this chapter's example the agent used twice the model calls of the workflow and about 14 times the tokens for the same refund. Prompt caching, smaller tool results and fewer steps are the levers.

**7. The system prompt says "never issue refunds over $200". Is that enough?**

No. A system prompt is an instruction the model usually follows; it is not a guarantee, and a confused or manipulated model can ignore it. A rule that must always hold belongs in code: the refund tool or a layer in front of it checks the amount and refuses or routes to a human approver. The prompt is still useful, because it stops the model from trying, but the enforcement is in the tool layer.

**8. What does "autonomy is a spectrum" mean for a design?**

That the choice is not agent or no agent. Between one model call and a free-running agent there are fixed chains, routers, and patterns where the model picks sub-tasks or decides when to stop inside a structure my code owns. I can also mix them: a router with an agent on one branch, or an agent whose risky tool is a fixed workflow. I would start at the lowest level that does the job and raise autonomy only where I can show the simpler design failing.

## Exercises

Solutions are in `code/ch01/solutions/`.

1. **Compounding arithmetic.** At 97% per-step success, at how many steps does a run's success rate first drop below 50%? What per-step rate do you need for a 90% success rate over 5, 10 and 20 steps? Write the two functions and check them against the table in this chapter. (`ex1_compounding.py`)
2. **A new route.** "Where is my order A-1002?" is the most common message Helpline receives. Apply the checklist: does it need an agent? Add an `order_status` route that handles it with a fixed sequence (extract the id, look the order up in code, word the answer) and decide what happens when the order does not exist. (`ex2_order_status_route.py`)
3. **A different complaint.** Write a scripted agent for this message from sofia@example.com: her headphones stopped charging after a few weeks, and she no longer wants the monitor, which is still in its box. Look at her orders in `worlds/helpline.py` first and work out what the policy allows. Run it and compare the sequence of tool calls with Lin's run: same tools, same loop, different path, and no refund issued by the agent. (`ex3_other_complaint.py`)
