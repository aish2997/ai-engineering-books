# Chapter 10: Durable, long-running agents

**What you will learn**

- What goes wrong when an agent run lasts longer than the process that started it, and which parts of a run have to survive a crash.
- How to checkpoint a run to disk and resume it, and why that alone still pays a refund twice.
- How to retry failed calls with backoff, and how to tell a failure worth retrying from one that is not.
- What an idempotency key is, who creates it, and why every tool with a side effect needs one.
- What durable execution is, how workflows, activities, timers and signals map onto an agent loop, and what the determinism rules forbid.
- When a durable execution engine is worth adopting and when a journal table is enough.

The agent loop from chapter 2 keeps everything in one Python process: the message list, the step counter, the result of the tool call it has just made. That is fine while a run takes four seconds. It stops being fine when a run takes twenty minutes, or waits two days for a person to approve something, because over that time the process will not stay alive. This chapter is about building an agent that finishes its task correctly even though the process running it is killed and restarted along the way.

The code is in `code/ch10/`. The model is scripted, as everywhere in this book: a function that looks at the conversation so far and returns the next tool call or the final answer. A live model would phrase things differently and might choose different steps, but nothing in this chapter depends on what the model says. The failures here are in the plumbing around it, and they are reproduced with real processes that are really killed.

## What breaks when a run outlives its process

A short list of things that end a process or stall a step, all of them routine:

- **Deploys.** You ship a new version, and the platform stops the old containers. Any run in progress dies with them. A team that deploys five times a day kills in-flight runs five times a day.
- **Crashes and evictions.** An out-of-memory kill, a node being drained, a spot instance being reclaimed, a bug in an unrelated code path.
- **Timeouts.** A serverless function has a maximum duration. A load balancer drops a connection that has been idle for 60 seconds. The model provider or a tool takes longer than your client is willing to wait.
- **Rate limits and overload.** The model API answers with HTTP 429 (too many requests) or 529/503 (overloaded). The step did not fail for good; it has to be tried again later.
- **Waiting.** The run needs something that takes hours: a human approval, a batch job, a customer's reply. No process should sit in `time.sleep` for two days.

An agent makes each of these worse than it is for an ordinary web request, for two reasons. A run is long, a chain of ten or forty model calls, so there are more moments at which to die. And a run has side effects part-way through: by step 6 it may already have issued a refund or sent an email, so "just run it again from the top" is not safe.

### What must survive

If the process dies, what do you need on disk to carry on? Less than you might think:

1. **The task and its identity.** Which ticket this run is for, under an id that stays the same across restarts.
2. **The conversation so far.** Every message: the user's request, each model reply including the tool calls it asked for, and each tool result. The model API is stateless (it remembers nothing between calls, chapter 2), so this list *is* the agent's state. Given the same messages, the model continues from the same point.
3. **Which side effects were requested and which are known to have completed.** This falls out of the message list if you write it carefully: a tool call with no recorded result is one whose outcome is unknown.
4. **Timers and pending waits.** "Waiting for approval since Tuesday 14:02, give up Friday 14:02."

What does not need to survive: the Python stack, local variables, open connections. You rebuild those.

## Case: Helpline pays a refund twice

Helpline's refund agent is handling ticket T-5001. Lin wants to return the webcam from order A-1008. She has opened it, so the 15% restocking fee applies: $59.00 × 0.85 = $50.15. The agent looks the order up, calls `issue_refund` for $50.15, and replies.

Tickets come from a queue. A worker process takes a ticket, runs the agent, and marks the ticket done when the reply has been sent. If the worker dies first, the ticket is still in the queue and the next worker picks it up. That is the standard, sensible design: no ticket is ever lost.

Now the worker is killed at the worst moment: after the payment provider has processed the refund, before anything records that it did. To reproduce this, the shop's refund ledger has to live outside the agent's process, as a real payment provider's does. `ch10/shop.py` wraps the shared `HelplineWorld` so that refunds are stored in a JSON file. And the kill has to be real:

```python
def crash_point(name: str) -> None:
    if os.environ.get("CRASH_AT") == name:
        print(f"    *** process killed at '{name}' ***", flush=True)
        os._exit(EXIT_CODE)
```

`os._exit` ends the process immediately. No `finally` block runs and no exception handler sees it, which is what a `kill -9` or a reclaimed machine looks like from inside the program. `ch10/crash_demo.py` launches the worker as a separate process with `CRASH_AT=after_tool:issue_refund`, waits for it to die, and launches it again, as a process supervisor would.

```text
$ python -m ch10.crash_demo naive
launch 1 (will be killed after the payment call)
  picked up ticket T-5001
  step 1: lookup_order -> {"id": "A-1008", "customer": "lin@example.com", "status": "delivered",
  step 2: issue_refund -> {"ok": true, "refund_id": "R-0001", "order_id": "A-1008", "amount": 50
  *** process killed at 'after_tool:issue_refund' ***
  exit code 137
launch 2 (restart)
  picked up ticket T-5001
  step 1: lookup_order -> {"id": "A-1008", "customer": "lin@example.com", "status": "delivered",
  step 2: issue_refund -> {"ok": true, "refund_id": "R-0002", "order_id": "A-1008", "amount": 50
  reply sent: I've refunded $50.15 for the webcam ($59.00 less the 15% restocking fee). It will arrive within 5 business days.
  exit code 0
payment provider's ledger:
  R-0001  A-1008  $50.15
  R-0002  A-1008  $50.15
total refunded on A-1008: $100.30  (WRONG: customer was owed $50.15)
```

Lin received $100.30. Nothing in either run looks wrong on its own: each transcript is a correct refund. The shop's own guard did not help either. `issue_refund` refuses to refund more than the order total, but A-1008 also contains a $99 microphone, so two webcam refunds fit under the $158.00 limit. A guard like that catches some duplicates by accident; it is not a defence.

The rest of the chapter fixes this twice: by hand, to see the mechanics, and then with a durable execution engine.

## Checkpoints and resumption by hand

The first instinct is to stop re-running the whole task. Save the state as you go, and on restart pick up where you left off. Chapter 6 used a checkpoint, a saved copy of a conversation's state, to continue a chat in a later session. Here it has a stricter job. A **checkpoint**, in the durable sense, is state written to storage that survives the process, at a point from which the run can be correctly continued. **Resumption** is loading the latest checkpoint and continuing from it.

For an agent the natural checkpoint is the message list, appended to after every model call and every tool result. `ch10/journal.py` stores one row per message in SQLite:

```python
class Journal:
    def append(self, run_id: str, message: Message) -> None:
        with self.db:  # one transaction: the row is on disk when this block ends
            self.db.execute(
                "insert into journal values (?, (select coalesce(max(seq), 0) + 1 from journal where run_id = ?), ?)",
                (run_id, run_id, json.dumps(to_plain(message))),
            )

    def load(self, run_id: str) -> list[Message]:
        rows = self.db.execute("select message from journal where run_id = ? order by seq", (run_id,))
        return [from_plain(json.loads(text)) for (text,) in rows]
```

The loop in `ch10/durable.py` is `run_agent` with three changes. It loads the journal before doing anything. It writes each message as soon as the message exists. And when it starts, it checks whether the last model reply asked for tool calls that have no result yet:

```python
def unanswered(messages: Sequence[Message]) -> list[ToolCall]:
    """Tool calls the model asked for that have no result in the journal yet."""
    answered = {m["tool_call_id"] for m in messages if m["role"] == "tool"}
    last_assistant = next((m for m in reversed(messages) if m["role"] == "assistant"), None)
    calls = last_assistant.get("tool_calls", []) if last_assistant else []
    return [tc for tc in calls if tc.id not in answered]
```

The core of the loop:

```python
    while True:
        pending = unanswered(messages)
        if not pending:
            reply = model.chat(messages, system=system, tools=specs)
            messages.append(assistant(reply))
            journal.append(run_id, messages[-1])  # the request is on disk before any tool runs
            ...
            pending = reply.tool_calls

        for tc in pending:
            ...
            result, is_error = execute(tool_set, tc)
            crash_point(f"after_tool:{tc.name}")  # the tool ran; its result is not yet recorded
            messages.append(tool_result(tc, result, is_error))
            journal.append(run_id, messages[-1])
```

The order of writes matters. The model's request is journalled *before* the tool runs, so that after a crash the loop knows a call was in flight. Run the same kill against this loop:

```text
$ python -m ch10.crash_demo journal
launch 1 (will be killed after the payment call)
  picked up ticket T-5001
  step 1: lookup_order -> {"id": "A-1008", "customer": "lin@example.com", "status": "delivered",
  step 2: issue_refund -> {"ok": true, "refund_id": "R-0001", "order_id": "A-1008", "amount": 50
  *** process killed at 'after_tool:issue_refund' ***
  exit code 137
launch 2 (restart)
  picked up ticket T-5001
  resuming from the journal: 4 messages
  step 2: issue_refund -> {"ok": true, "refund_id": "R-0002", "order_id": "A-1008", "amount": 50
  reply sent: I've refunded $50.15 for the webcam ($59.00 less the 15% restocking fee). It will arrive within 5 business days.
  exit code 0
payment provider's ledger:
  R-0001  A-1008  $50.15
  R-0002  A-1008  $50.15
total refunded on A-1008: $100.30  (WRONG: customer was owed $50.15)
```

The restart was better behaved. It did not repeat the lookup or the model call that preceded the refund; it resumed from four journalled messages. And it still paid twice.

The journal ends with the model asking for `issue_refund` and no result. From that, the restarted worker cannot tell which of two things happened: the process died before the call reached the provider, or after. If it skips the call, some customers never get their money. If it repeats the call, some get it twice. It repeats, because losing a refund silently is worse, and that is the correct choice for the loop to make.

You cannot close this gap by moving the journal write. Calling the provider and writing your own database are two separate operations on two separate systems, and a process can die between any two operations. Write the result first and you have recorded a payment that may never happen. Checkpointing narrowed the window from "the whole run" to "one tool call", which matters a great deal for cost and speed, but the window is still open.

## At-least-once execution

What the loop now offers has a name. **At-least-once execution** means every step is guaranteed to run, and may run more than once. The alternative you can actually build is at-most-once: never repeat, and accept that a step is sometimes lost. "Exactly once" for a call to another system is not something a caller can achieve alone, for the reason above: after a crash or a timeout, you do not know whether your request arrived.

Queues, schedulers, webhook senders and durable execution engines all choose at-least-once. The consequence for you as the author of an agent's tools is a rule worth stating flatly: **every tool with a side effect will sometimes be called twice with the same intent, and must be built so that the second call does no harm.**

Chapter 3 introduced the word for that property. A tool is idempotent if calling it twice with the same arguments leaves the world in the same state as calling it once. `update_address(order, "14 Elm Street")` is naturally idempotent: setting the address twice is the same as setting it once. `cancel_order` almost is; the second call fails with "already cancelled", which the caller can treat as success. `issue_refund` is not: each call moves money. Sending an email, creating a ticket, charging a card and appending a row are all in the same category, and they need help.

## Idempotency keys

An **idempotency key** is a unique string the caller attaches to a request so the receiver can recognise a repeat. The receiver stores the key with the response it gave. If the same key arrives again, it returns the stored response and does nothing else. Payment APIs offer this as a matter of course, usually as an `Idempotency-Key` request header.

The provider side, in `ch10/shop.py`:

```python
    def issue_refund(self, order_id: str, amount: float, reason: str, idempotency_key: str = "") -> dict[str, Any]:
        if idempotency_key and idempotency_key in self.keys:
            # Seen this request before: answer as before, pay nothing.
            return {**self.keys[idempotency_key], "replayed": True}
        response = super().issue_refund(order_id, amount, reason)
        if idempotency_key:
            self.keys[idempotency_key] = response
        self._save()
        ...
```

The interesting design question is who makes the key and from what. Three rules:

- **Your loop makes it, not the model.** If the key were a tool parameter, the model would have to invent a string and then reproduce it exactly after a restart. It has no reason to. `PersistentWorld.tools()` removes `idempotency_key` from the schema the model sees.
- **It is derived from things that are the same on every attempt at this step.** A random UUID generated at call time is useless, because the retry would generate a different one. The run id and the step number are stable, since both come from the journal.
- **It identifies the intent, not the arguments.** Do not hash `(order_id, amount)`. A customer who returns two identical webcams from one order is owed two refunds of the same amount, and a key built from the arguments would swallow the second.

```python
key = f"{run_id}:step-{step}"  # same run, same step -> same key, on every attempt
tool_set = {n: with_key(t, key) for n, t in by_name.items()} if keyed else by_name
```

`with_key` binds the key into any tool whose function accepts one. With that in place:

```text
$ python -m ch10.crash_demo keyed
launch 1 (will be killed after the payment call)
  ...
  step 2: issue_refund -> {"ok": true, "refund_id": "R-0001", "order_id": "A-1008", "amount": 50
  *** process killed at 'after_tool:issue_refund' ***
  exit code 137
launch 2 (restart)
  picked up ticket T-5001
  resuming from the journal: 4 messages
  step 2: issue_refund -> {"ok": true, "refund_id": "R-0001", "order_id": "A-1008", "amount": 50
  reply sent: I've refunded $50.15 for the webcam ($59.00 less the 15% restocking fee). It will arrive within 5 business days.
  exit code 0
payment provider's ledger:
  R-0001  A-1008  $50.15
total refunded on A-1008: $50.15  (correct)
```

The restarted worker still called `issue_refund` a second time. The provider recognised key `T-5001:step-2`, returned refund R-0001 again, and paid nothing. The loop is still at-least-once; the tool now tolerates it. The two halves together, at-least-once execution plus idempotent effects, give the outcome people mean when they say "exactly once".

When the system you call has no idempotency support, you have to approximate it: put your key in a field the provider stores and lets you search (a reference, a memo, a metadata field), and look for it before acting. Exercise 3 builds this and shows its weakness: two workers that check at the same moment both find nothing.

## Retries, backoff, and which failures to retry

Crashes are the rare case. The everyday case is a call that fails or times out while the process is perfectly healthy. A **retry policy** says how many times to try again, how long to wait between attempts, and which errors qualify.

Waiting matters. If a service is overloaded and a thousand clients retry instantly, they keep it overloaded. **Exponential backoff** multiplies the wait after each failure, for example 1 s, 2 s, 4 s, 8 s, up to a cap. Jitter adds a random spread to each wait so that clients which failed together do not all return together.

```python
@dataclass
class RetryPolicy:
    max_attempts: int = 4
    initial_delay: float = 1.0  # seconds before the second attempt
    backoff: float = 2.0  # each delay is this many times the one before
    max_delay: float = 30.0
    jitter: float = 0.25  # spread each delay by up to +/- 25%
    retry_on: tuple[type[Exception], ...] = (Timeout, ConnectionError)
```

Which failures to retry is the more important decision:

| Failure | Retry? | Why |
| --- | --- | --- |
| Timeout, connection reset | Yes, with a key if the call has a side effect | Outcome unknown; may have succeeded |
| HTTP 429 (rate limited) | Yes; wait at least as long as the `Retry-After` header says | Nothing happened; you were told to slow down |
| HTTP 500, 502, 503, 529 | Yes, with backoff | Usually transient |
| HTTP 400, 404, 422, a validation error | No | The same request will fail the same way |
| HTTP 401, 403 | No | Credentials or permissions; a human must fix it |
| The model returns malformed tool arguments | Not by resending; return the error to the model | The fix is a different request, which the model writes |

The last row is specific to agents. An agent has two layers that can retry. Your code can repeat the identical call. The model can read an error and decide what to do, which is the mechanism from chapter 2 where every failure becomes a tool result. Use code for failures where the identical call may work next time, and the model for failures where the call itself must change. A timeout handed to the model costs a full model call, with the entire context re-sent, for a decision that needed no intelligence. Exercise 2 measures it on this chapter's refund: two timeouts handled by the model take five model calls and 3,817 input tokens; handled by a retry wrapper, three calls and 2,139. (Token counts in this book come from a rough estimate of four characters per token on scripted runs. They are illustrations, as are all the chapter's numbers.)

`ch10/retry_demo.py` runs four situations. The shared `HelplineWorld(faults={"issue_refund": 2})` makes the tool fail twice before anything changes; this chapter's `PersistentWorld` adds `lost_responses`, the harmful kind of timeout, where the payment goes through and the reply never arrives.

```text
$ python -m ch10.retry_demo
delays for attempts 1-6 without jitter: [1.0, 2.0, 4.0, 8.0, 16.0, 30.0]

1. the provider is down for two calls (fails before anything changes)
  attempt 1 failed: issue_refund timed out before it started; nothing was changed; retrying in 0.91s
  attempt 2 failed: issue_refund timed out before it started; nothing was changed; retrying in 1.65s
  ok: R-0001
  waited 2.56s in total; provider has paid $50.15 on A-1008

2. a request that can never succeed (amount above the order total)
  failed, not retried: amount must be more than 0 and at most 158.00, the amount not yet refunded on this order
  waited 0.00s in total; provider has paid $0.00 on A-1008

3. the payment goes through but the response is lost; retried with no key
  attempt 1 failed: issue_refund timed out waiting for the response; retrying in 0.91s
  ok: R-0002
  waited 0.91s in total; provider has paid $100.30 on A-1008

4. the same lost response; retried with an idempotency key
  attempt 1 failed: issue_refund timed out waiting for the response; retrying in 0.91s
  ok: R-0001 (replayed by the provider)
  waited 0.91s in total; provider has paid $50.15 on A-1008
```

Situation 3 is the double refund again with no crash anywhere. A retry is a restart in miniature: in both, the caller repeats a call whose outcome it does not know. From the caller's side, timeouts 1 and 3 look identical. The error text in the first says "nothing was changed", but a real network timeout carries no such assurance. So the rule is the same one: retrying a write is only safe with an idempotency key.

Model calls need the same policy. Provider SDKs retry 429s and 5xx responses a couple of times by default; check the setting in the one you use, and make sure your own wrapper does not multiply it (three attempts inside three attempts is nine calls).

## Durable execution

Step back and look at what the journal did. Every step's result was recorded as soon as it existed. Recovery consisted of reading the record back and continuing from the first step without a result. That is the whole idea of **durable execution**: run a program so that the result of every step is persisted, and after any failure reconstruct the program's state by **replay**, which means re-running the code from the top and feeding it recorded results in place of re-executing finished steps.

The hand-built loop is a small durable execution engine for one shape of program. Count what it still lacks:

- **Timers.** "Wait three days for approval" needs a persisted deadline and something that wakes the run up when it passes.
- **Outside events.** An approval arriving has to be delivered to the right run, whether that run is active, between workers or mid-restart.
- **Somebody to restart it.** The demo script relaunched the worker. In production something must notice a dead run, and must make sure two workers never resume the same run at once.
- **Retries with policy** on every step, timeouts on every step, and a record of each attempt.
- **Visibility.** A way to list runs that are stuck and to see which step each is on.
- **Code changes.** A run that started on yesterday's code and resumes on today's.

You can build all of this on a database and a queue, and plenty of teams do. A durable execution engine is the same list, already built. Temporal is the one this chapter walks through. The concepts carry over to the others.

### Workflows and activities

A durable execution engine splits your program in two.

An **activity** is a function that does something in the outside world: a network call, a database write, anything that can fail or return a different answer next time. The engine runs it, records its result, and retries it under a retry policy. An activity is executed at least once.

A **workflow**, in Temporal's sense, is the function that decides what happens in what order. It calls activities, waits on timers, reacts to events. Its state is never saved directly. The engine keeps a history, an append-only log of events (activity scheduled, activity completed with this result, timer started, timer fired), and rebuilds the workflow's state by replaying the function against that history. Chapter 1 used "workflow" for a system whose control flow is fixed in your code, as opposed to an agent. This is a different meaning: a Temporal workflow is any durable function, and it can perfectly well contain an agent loop whose next step is chosen by a model.

For an agent the mapping is direct:

| Piece of the agent | Where it goes | Why |
| --- | --- | --- |
| The loop: call model, run tools, repeat, stop | Workflow | Pure control flow; cheap to replay |
| Each model call | Activity | Network call, slow, fails, and non-deterministic |
| Each tool call | Activity | Side effects; needs retries and a timeout |
| The message list | Workflow state, rebuilt from recorded activity results | It is the checkpoint |
| Waiting for a human | A timer and a signal inside the workflow | Survives restarts for days |

Making each model call an activity has a consequence that is easy to miss: after a crash, the workflow does not ask the model again for decisions it has already made. The recorded reply is replayed. A resumed run cannot take a different path through steps it has finished. It also means completed model calls are never paid for twice.

### Determinism rules

Replay only works if the workflow function makes the same decisions every time it is given the same history. So workflow code must be deterministic. Inside a workflow you may not:

- read the clock (`datetime.now()`, `time.time()`) or generate randomness or UUIDs with the standard library;
- do any I/O: no HTTP, no database, no files, and so no model call and no tool call;
- start threads, or read global state that changes.

Anything of that kind goes in an activity, or uses the engine's replay-safe substitute (Temporal's Python SDK provides `workflow.now()`, `workflow.random()` and `workflow.uuid4()`). Your idempotency keys follow the same logic: derive them from the workflow id and a step counter, both of which replay identically.

The rule also constrains deployments. If you change the order of steps in a workflow while runs are in flight, a run recorded by the old code is replayed by the new code, and the history no longer matches what the code asks for. Exercise 4 does this on purpose, adding one activity in front of the first model call, and Temporal refuses to continue with a nondeterminism error. Engines provide versioning tools for this. Budget for learning them before you have week-long runs in production.

### Timers and signals

A workflow can sleep or wait with a timeout for any length of time. The engine stores the deadline; no process is held open. A **signal** is a message sent from outside to a specific running workflow, for example "approved by Dana". The workflow declares a handler for it, and the signal is recorded in the history like any other event, so it is not lost if no worker is running when it arrives. Together these express "pause until a person decides, for at most three days" in three lines. Chapter 12 covers approval design itself: what the approver sees and what happens on rejection.

## Tool walkthrough: Temporal

Temporal is an open-source durable execution engine: a server that stores workflow histories and hands out work, and SDKs in which you write workflows and activities. Your code runs in your own worker processes, which poll the server for tasks. This walkthrough uses the Python SDK, `temporalio` 1.37.0. I checked the documentation at `docs.temporal.io/develop/python` (workflow basics, activity basics, message passing, failure detection, testing suite, Python SDK sandbox) and `docs.temporal.io/activity-definition` on 1 December 2026, and I ran everything below against the SDK's local test server, `WorkflowEnvironment.start_time_skipping()`, which downloads a small server binary on first use and needs no account.

The two kinds of activity, from `ch10/temporal_agent.py`:

```python
@activity.defn
async def call_model(messages: list[dict]) -> dict:
    """One model call. Offline this is the scripted model; live it is a network call."""
    reply = refund_model().chat([from_plain(m) for m in messages], system=SYSTEM_PROMPT, tools=[t.spec() for t in shop.tools()])
    return to_plain(assistant(reply))


@activity.defn
async def run_tool(request: ToolRequest) -> dict:
    """One tool call. Returns what the model should read; raises what Temporal should retry."""
    tool = {t.name: t for t in shop.tools()}[request.name]
    args = dict(request.args)
    if request.name == "issue_refund":
        args["idempotency_key"] = request.idempotency_key
    print(f"    activity {request.name}, attempt {activity.info().attempt}", flush=True)
    try:
        result = tool.fn(**args)
    except Timeout:
        raise  # transient: let the retry policy handle it
    except ToolError as exc:
        return {"content": f"error: {exc}", "is_error": True}  # the model's to deal with
    crash_point(f"after_tool:{request.name}")
    return {"content": str(result), "is_error": False}
```

`run_tool` contains the retry table from earlier in two `except` clauses. An exception that leaves the activity is Temporal's to retry. An error the model should read is a normal return value. (With a live model, use the provider's async client inside `call_model`, or declare the activity as a plain `def` and give the worker a thread pool, so that a blocking call does not stall the worker.)

The workflow is the agent loop:

```python
@workflow.defn
class RefundAgent:
    def __init__(self) -> None:
        self.decision: str | None = None
        self.waiting_for_approval = False

    @workflow.signal
    def decide(self, decision: str) -> None:
        """A human approver's answer: "approve" or "reject"."""
        self.decision = decision

    @workflow.run
    async def run(self, ticket: Ticket) -> str:
        messages: list[dict] = [{"role": "user", "content": ticket.task}]
        step = 0
        while True:
            reply = await workflow.execute_activity(
                call_model, messages, start_to_close_timeout=timedelta(seconds=60), retry_policy=MODEL_RETRY
            )
            messages.append(reply)
            if not reply.get("tool_calls"):
                return reply["content"]
            for tc in reply["tool_calls"]:
                step += 1
                if tc["name"] == "issue_refund" and tc["args"]["amount"] > REFUND_LIMIT and not await self.approved():
                    result = {"content": "error: refund over $200 was not approved; escalate to a human", "is_error": True}
                else:
                    request = ToolRequest(tc["name"], tc["args"], idempotency_key=f"{ticket.id}:step-{step}")
                    result = await workflow.execute_activity(
                        run_tool, request, start_to_close_timeout=timedelta(seconds=5), retry_policy=TOOL_RETRY
                    )
                messages.append({"role": "tool", "tool_call_id": tc["id"], "name": tc["name"], **result})

    async def approved(self) -> bool:
        """Wait up to three days for a human's signal. The wait survives restarts."""
        self.waiting_for_approval = True
        try:
            await workflow.wait_condition(lambda: self.decision is not None, timeout=APPROVAL_WAIT)
        except asyncio.TimeoutError:
            return False
        finally:
            self.waiting_for_approval = False
        return self.decision == "approve"
```

Compare it with `run_durable`. The journal is gone: `messages` is an ordinary local list, and Temporal rebuilds it by replaying the recorded results of `execute_activity`. The `unanswered` function is gone, because the engine knows which activity was in flight. The retry wrapper has become `retry_policy=RetryPolicy(initial_interval=..., backoff_coefficient=2.0, maximum_attempts=4)`. Set `maximum_attempts` deliberately: the documented default is unlimited attempts. What is *not* gone is the idempotency key. The Temporal documentation says activities may be executed more than once and recommends making them idempotent, with keys enforced by the service the activity calls. The engine moves the at-least-once problem to exactly one well-defined place. It does not remove it.

The imports at the top of the workflow file are wrapped in `with workflow.unsafe.imports_passed_through():`. The Python SDK runs workflow code in a sandbox that re-imports the module for each run and blocks known non-deterministic calls; that context manager marks imports that are safe to share.

`ch10/temporal_demo.py` starts the test server and runs workers as separate processes, so that they can be killed. Output from my run, with a warning line about the test server's version removed:

```text
$ python -m ch10.temporal_demo
1. the worker is killed after the payment call, before the result is recorded
    worker started
    activity lookup_order, attempt 1
    activity issue_refund, attempt 1
    *** process killed at 'after_tool:issue_refund' ***
    first worker exited with code 137
    worker started
    activity issue_refund, attempt 2
  result: I've refunded $50.15 for the webcam ($59.00 less the 15% restocking fee). It will arrive within 5 business days.
  ledger: refunds: R-0001 A-1008 $50.15 | escalations: none
  history: 35 events; replayed with no activity run
  ledger: refunds: R-0001 A-1008 $50.15 | escalations: none

2. a $329 refund waits for approval; the worker is killed during the wait
    worker started
    activity lookup_order, attempt 1
    first worker killed while the workflow waits (exit code -9)
    signal sent: approve
    worker started
    activity issue_refund, attempt 1
  result: Your refund of $329.00 for the monitor has been approved and paid. It will arrive within 5 business days.
  ledger: refunds: R-0001 A-1007 $329.00 | escalations: none

3. the same refund, and nobody answers for three days
    worker started
    activity lookup_order, attempt 1
    activity escalate_to_human, attempt 1
  result: Your refund of $329.00 needs a colleague's approval. I've passed it on (ticket ESC-001) and they will email you.
  first to last event in the history: 3 days
  ledger: refunds: none | escalations: ESC-001
```

Scene 1 is this chapter's bug. The worker died after paying. The server never heard back, the activity's five-second timeout expired, and the server gave attempt 2 to the new worker, which did not repeat the lookup or the model calls. The key made the second payment a no-op. The scene then fetches the finished run's history and replays it with `Replayer(workflows=[RefundAgent]).replay_workflow(history)`: the workflow code runs start to finish against 35 recorded events, and the ledger does not change, because replay executes no activity.

In scene 2 the signal is sent while no worker exists at all. The server holds it, the second worker replays the history up to the wait, receives the signal and continues. In scene 3 the time-skipping test server fast-forwards through timers instead of waiting for them, so the three-day timeout fires at once. The same test would be a three-day wait against a real server, which is why the test environment exists.

Two notes on what I had to do to make this run. The workers set `max_cached_workflows=0`. By default a worker keeps running workflows in memory and the server routes follow-up work to that same worker; in my runs the test server did not hand a task addressed to the killed worker to the new one, and scene 1 hung. Turning the cache off forces a replay from history on every task, which is slower and is not what you want in production. I did not test whether a full Temporal server behaves differently. And the test server is a test tool: production needs Temporal Cloud or a self-hosted cluster with its own database, which is the real cost of adopting it.

One limit to plan for: the documentation says a workflow is terminated when its history exceeds 51,200 events, with warnings from 10,240. Scene 1 used 35 events for three tool steps, so a long agent run will not reach it, but an agent that loops for weeks would, and has to use Temporal's Continue-As-New to start a fresh history with carried-over state.

Alternatives with the same model: Restate, DBOS (durable execution as a library on top of Postgres), Inngest, and the cloud providers' workflow services. LangGraph's checkpointers (chapter 6) give you resumption of the graph's state; the idempotency of what the tools do remains your job there as well.

## When durable execution is overkill

Adopting an engine means running or renting a server, learning the determinism rules, and accepting a new way for deployments to go wrong. It is not worth that for every agent.

- **Runs of a few seconds with a user waiting.** If the process dies, the user retries. Make the write tools idempotent and stop there.
- **Read-only agents.** A research agent that crashes can be re-run from the top. You lose tokens and nothing else. A cache of tool results gets most of that back.
- **A handful of steps and one write.** The journal table from this chapter, about 60 lines, plus idempotency keys is a defensible production design. Many teams run exactly that on Postgres.

Reach for an engine when several of these are true: runs last minutes to days; they wait on people or outside events; they contain several side effects that must each happen once; you need to see and operate on stuck runs; or you have already built timers, a run-reaper and a retry table by hand and are now maintaining them.

The order of work is the same in every case. Idempotent tools first: they are needed with or without an engine, and they are the part no engine can do for you. A checkpoint second. An engine third, if the list above says so.

## Common mistakes

- **Checkpointing and believing the problem solved.** A checkpoint tells you where to resume. It cannot tell you whether the step in flight took effect. Without idempotent tools, resumption repeats side effects.
- **Letting the model supply the idempotency key,** or generating a random one at call time. In both cases the retry carries a different key and the provider sees a new request.
- **Building the key from the arguments.** Two legitimate refunds of the same amount on one order collapse into one. Key on the run and the step.
- **Recording "done" before doing.** Writing the result to the journal and then calling the provider turns a possible double payment into a possible missing one, with a record that says it happened.
- **Relying on a read-before-write check alone.** "Look up whether a refund exists, then refund" works until two workers run it concurrently. It also leaves the decision to the model unless you enforce it in code.
- **Retrying everything.** A 400 retried four times with backoff is the same failure, delivered 15 seconds later. Classify errors.
- **Stacked retries.** The SDK retries three times, your wrapper three times, the queue redelivers three times: 27 attempts against a struggling service.
- **No cap on attempts or total time.** An activity that retries forever on a permanent failure is a run that never finishes and never alerts anyone.
- **Non-deterministic code in a workflow.** A `datetime.now()` or a direct HTTP call in the workflow body works in testing and breaks on the first replay.
- **Model calls in the workflow body.** The model is the least deterministic thing in the system. It belongs in an activity so that its recorded reply is replayed.
- **Changing workflow code under in-flight runs** without the engine's versioning mechanism.

## Summary

A long agent run will outlive its process, so its state has to live outside the process. For an agent that state is small: the task id, the message list and any pending waits. Writing the message list to a journal after every step lets a restarted worker resume without repeating finished work. It does not make the step that was in flight safe, because a caller cannot know whether a call that never returned took effect. Loops, queues and engines therefore all execute steps at least once, and every tool with a side effect has to tolerate being called twice. Idempotency keys, created by your code from the run id and step number and enforced by the system that performs the effect, are how. Retries are the same problem at a smaller scale: use backoff, retry only failures that might go differently next time, and send the others back to the model. Durable execution engines package the journal, replay, retries, timers, signals and operations into one system; the agent loop becomes a deterministic workflow, and each model call and tool call becomes an activity. They are worth their cost for long, stateful runs with several side effects, and no engine removes the need for idempotent tools.

## Terms introduced

- **durable execution**: running a program so that the result of every step is persisted and the program can be continued after any failure by replaying those results.
- **checkpoint (durable)**: state written to storage that outlives the process, at a point from which the run can be correctly continued.
- **resumption**: loading the latest checkpoint after a failure and continuing the run from there without starting over.
- **retry policy**: the rule for repeating a failed call: how many attempts, how long to wait between them, and which errors qualify.
- **exponential backoff**: waiting longer after each failed attempt by multiplying the delay, usually with a cap and random jitter.
- **idempotency key**: a unique string sent with a request so the receiver can recognise a repeat and return the first response without performing the action again.
- **at-least-once execution**: a guarantee that every step runs, with the possibility that it runs more than once.
- **workflow (Temporal)**: a deterministic function that orchestrates activities, timers and signals, whose state the engine rebuilds from a recorded history.
- **activity**: a function that touches the outside world, run by the engine with a timeout and retries, whose result is recorded in the workflow's history.
- **replay**: re-running workflow code against its recorded history so that completed steps return their saved results and are not executed again.
- **signal**: a message sent from outside to a specific running workflow, recorded in its history and delivered even across restarts.

## Interview questions

**1. Your agent issued a refund, then the worker crashed before saving the result. On restart it refunded again. How do you fix it?**

Two changes. Persist the run's messages after every step, so a restart resumes at the unfinished tool call instead of the beginning. Then make the refund idempotent: the loop derives an idempotency key from the run id and step number, sends it with the request, and the payment provider returns the original response if it sees the key again. The checkpoint alone is not enough, because after the crash the worker cannot know whether the in-flight call reached the provider; it has to repeat the call, so the call must be safe to repeat.

**2. Why can't you get exactly-once execution for a tool call?**

Calling the external system and recording that you called it are two operations on two systems, and the process can die between them. After a crash or a timeout the caller does not know whether the request arrived. It can either never retry (at-most-once, some actions lost) or retry (at-least-once, some actions repeated). The practical answer is at-least-once delivery combined with idempotent handling on the receiving side, which gives exactly-once effects.

**3. Who should generate the idempotency key for an agent's tool call, and from what?**

The harness, not the model and not a random generator at call time. It must be identical on every attempt at the same logical step, so derive it from stable identifiers: the run or ticket id plus the step number or the tool call's id as recorded in the journal. Do not build it from the arguments alone, since two legitimate identical actions would then be merged.

**4. Which failures should be retried automatically, and which should go back to the model?**

Retry in code when the identical request may succeed later: timeouts, connection errors, 429s (respecting `Retry-After`) and 5xx responses, with exponential backoff, jitter and a cap on attempts. Do not retry validation errors, not-found or permission errors. Return those to the model as tool results, because the fix is a different call or a different plan. Handling transient errors in code avoids paying for a model call that re-sends the whole context just to decide "try again".

**5. Explain durable execution, and map an agent onto workflows and activities.**

A durable execution engine records the result of every step in a history and, after a failure, re-runs the orchestration code against that history so that finished steps return their recorded results. The orchestration code is the workflow and must be deterministic. Anything that touches the outside world is an activity, executed at least once with timeouts and retries. For an agent, the loop is the workflow; each model call and each tool call is an activity; the message list is workflow state rebuilt from the recorded activity results; waiting for a human is a timer plus a signal.

**6. Why does the model call have to be an activity, not code inside the workflow?**

Workflow code is replayed and must make the same decisions each time. A model call is network I/O and is non-deterministic, so it breaks both rules. As an activity, its reply is recorded once and replayed, which also means a resumed run does not re-decide past steps and does not pay for those tokens again.

**7. An agent has to wait up to three days for a manager's approval. How do you implement the wait?**

Not with a sleeping process. Persist the run's state and a deadline, release the worker, and resume when either an approval event arrives or the deadline passes. By hand that is a row in a database plus a scheduler that scans for due deadlines and an endpoint that records the approval and enqueues the run. In a durable execution engine it is a wait with a timeout inside the workflow and a signal handler that sets the decision. On timeout the agent takes a defined path, such as escalating.

**8. When would you not use Temporal or a similar engine for an agent?**

When runs are short and a user can simply retry, when the agent only reads, or when there are a few steps and one write. Idempotent tools plus a journal table cover those. An engine adds a server to operate, determinism constraints and workflow versioning. It earns that for runs lasting minutes to days, with human waits, several side effects, and a need to observe and operate on in-flight runs.

## Exercises

Solutions are in `code/ch10/solutions/`.

1. **Crash everywhere.** `durable.py` has three crash points: `after_model`, `after_tool:lookup_order` and `after_tool:issue_refund`. Write a script that, for each crash point and for both the `journal` and `keyed` modes, kills the worker there, restarts it until it succeeds, and prints the total refunded. Which combinations pay twice, and why only those? Solution: `ex1_crash_everywhere.py`.

2. **Retry in code versus retry by the model.** Run the refund agent with `PersistentWorld(faults={"issue_refund": 2})`, once with the plain tools and once with every tool wrapped in `with_retry`. Compare model calls, errors shown to the model and input tokens. Solution: `ex2_retry_in_code.py`.

3. **A provider without idempotency keys.** Assume `issue_refund` takes no key. Write `refund_once(world, key, ...)` that stores the key in the refund's `reason` field and checks for an existing refund carrying it before paying. Test it with `lost_responses=1`. Then describe the case in which it still pays twice. Solution: `ex3_no_key_support.py`.

4. **Break determinism.** (Needs `temporalio`.) Record the history of a finished `RefundAgent` run, then replay it against a changed workflow that executes an extra activity before the first model call. Read the error. How would you ship that change safely with runs in flight? Solution: `ex4_nondeterminism.py` and `ex4_changed_workflow.py`; the safe route is the engine's versioning (patching) API or routing only new runs to the new code.
