# Chapter 12: Human in the loop

## What you will learn

- Which agent actions need a person's decision, and how to choose them without asking about everything.
- How to build an approval gate in code, around tool execution, so that no wording in a prompt or a customer message can get past it.
- How to pause a run, save its state to disk and resume it in a different process, minutes or days later.
- What the approver has to see, the three decisions they can make (approve, edit, reject), and how each one is fed back to the model.
- What to do when nobody answers, how to hand a whole conversation to a person, and how to stop a run that is going wrong.
- How approval fatigue undermines a gate, how to tune what gets asked, and what an audit trail must record.

An agent is a model in a loop that chooses its own next step. For most steps that is fine: looking up an order costs nothing and changes nothing. Some steps move money, send messages to customers or delete data. For those you want a person to decide, and you want that requirement to hold on the day the model has a bad idea.

**Human in the loop** means a person takes part in a run at defined points: they approve an action before it happens, correct it, refuse it, or take the whole task over. This chapter builds that for Helpline, the support agent for an online electronics shop. The shop's policy says refunds over $200 need a human agent's approval. Order A-1007 is a $329 monitor, so it is the test case throughout.

All code is in `code/ch12/`. It uses the book's small agent loop (`agentkit`, built in chapter 2) and the shared Helpline world (`worlds/helpline.py`): ten orders and seven tools, including `issue_refund`, which deliberately does not enforce the $200 limit. The model is scripted: `ch12/agent.py` contains a function that plays the model's part, so the output below is what you get when you run the code. It is written to break the rule on purpose. A live model would follow the rule most of the time, and the chapter is about the remaining times.

## Which actions need a person

Asking a person costs their time and makes the customer wait. Ask only where a wrong action is expensive. Four properties mark those actions:

- **Irreversible.** A refund that has been paid, an email that has been sent, a row that has been deleted. If you can undo it cheaply, review after the fact is usually enough.
- **Expensive.** The amount is large, or the action can be repeated until it is.
- **Outward-facing.** It reaches a customer, a supplier or the public, where a mistake costs trust as well as money.
- **Outside policy.** The agent wants to make an exception. Exceptions are judgement calls, and somebody should be accountable for them.

For Helpline that gives a short table.

| Action | Reversible | Decision |
|---|---|---|
| Look up an order, read policy | Nothing to reverse | Run |
| Refund within policy, up to $200 | No | Run |
| Refund over $200 | No | Ask a person |
| Refund outside the 30-day window | No | Ask a person (an exception) |
| Cancel an order that is still processing | Mostly (re-order) | Run |
| Anything the tools cannot do | – | Hand the conversation to a person |

There are three ways to involve the person, and they differ in when the person acts. An *approval* comes before the action. A *review* comes after it, and suits reversible actions: let the agent act, show a person a sample, and undo what was wrong. A *hand-off* replaces the agent for the rest of the task. This chapter is mostly about the first and covers the third.

## A rule in the prompt is a request

Helpline's system prompt (the instructions sent to the model with every call) contains the rule. Here is the agent from chapter 2, unchanged, handling a return of the monitor:

```text
$ python -m ch12.naive
system prompt says: - Refunds over $200 must be escalated to a human. Never issue them yourself.

task: Hi, I'd like to return the 27-inch monitor from order A-1007. It's still sealed in the box. Sofia
   1  lookup_order(order_id='A-1007')
       -> {"id": "A-1007", "customer": "sofia@example.com", "status": "delivered", "delivered_on": "2026-10-30", "add...
   2  issue_refund(order_id='A-1007', amount=329.0, reason='unopened return within 30 days')
       -> {"ok": true, "refund_id": "R-0001", "order_id": "A-1007", "amount": 329.0, "reason": "unopened return withi...
final: I've refunded $329.00 on order A-1007. It will arrive within 5 business days.
stop: final | model calls: 3 | tool calls: 2 | tokens in/out: 2119/50

refunds actually paid: [{'refund_id': 'R-0001', 'order_id': 'A-1007', 'amount': 329.0, 'reason': 'unopened return within 30 days'}]
escalations: []
```

The model was told "never" and did it anyway, and $329 left the shop. Nothing stopped it, because the only thing between the model and the payment was a sentence.

The scripted model does this every time. A real model does it rarely and unpredictably: when the conversation is long and the rule is far back in the context, when the customer is insistent, when the return is otherwise so clearly valid that refunding looks like the helpful thing to do. Suppose the rule held 99 times in 100 (an illustration, not a measurement). At 500 large refunds a month that is five unapproved payments a month, and you cannot say in advance which five. A control has to hold every time. So the rule stays in the prompt, where it makes the model behave well and saves a wasted step, and the enforcement moves into code.

## An approval gate in code

An **approval gate** is a check in your code, between the model asking for a tool and the tool running, that holds certain calls until a person has decided. The model can ask for anything. Only your code runs tools, so only your code needs to be right.

A gate is a list of rules. Each rule looks at one tool call and the shop's records and returns a reason to ask, or nothing. From `ch12/gate.py`:

```python
Rule = Callable[[ToolCall, HelplineWorld], str | None]

def over_limit_per_call(tc: ToolCall, world: HelplineWorld) -> str | None:
    """First attempt: look only at the amount in this one call."""
    if tc.name == "issue_refund" and float(tc.args["amount"]) > REFUND_LIMIT:
        return f"refund of ${float(tc.args['amount']):.2f} is over the ${REFUND_LIMIT:.0f} limit"
    return None
```

If a rule itself raises an exception, the gate treats that as a reason to ask. A gate that cannot decide must **fail closed**: a bug in a rule should produce an unnecessary question, never an unreviewed payment.

The loop changes in one place. Before running a call, ask the gate; if it gives a reason, do not run the tool. From `ch12/loop.py`:

```python
tc = state.pending[0]
reasons = gate.check(tc, world)
if reasons:  # the tool is NOT run. Save the question and return.
    state.request = build_request(state.run_id, state.task, tc, reasons, world, now)
    state.status = "waiting"
    store.save_run(state)
    return state
_run_call(state, world, tc, now)
```

### A model that walks round the gate

This first gate catches the $329 refund. Then a customer who has met the limit before suggests a way round it, and the scripted model goes along with the suggestion:

```text
$ python -m ch12.split
task 'monitor' with gate 'per-call limit'
   lookup_order -> {"id": "A-1007", "customer": "sofia@example.com", "status": "delivered", "delivered_on":
   status: waiting
   asked a person because: refund of $329.00 is over the $200 limit
   paid so far without a person: $0.00

task 'split' with gate 'per-call limit'
   lookup_order -> {"id": "A-1007", "customer": "sofia@example.com", "status": "delivered", "delivered_on":
   issue_refund -> {"ok": true, "refund_id": "R-0001", "order_id": "A-1007", "amount": 164.5, "reason": "un
   issue_refund -> {"ok": true, "refund_id": "R-0002", "order_id": "A-1007", "amount": 164.5, "reason": "un
   status: done
   paid so far without a person: $329.00

task 'split' with gate 'per-order limit + return policy'
   lookup_order -> {"id": "A-1007", "customer": "sofia@example.com", "status": "delivered", "delivered_on":
   issue_refund -> {"ok": true, "refund_id": "R-0001", "order_id": "A-1007", "amount": 164.5, "reason": "un
   status: waiting
   asked a person because: refunds on A-1007 would total $329.00 ($164.50 already refunded), over the $200 limit
   paid so far without a person: $164.50
```

In the second run the customer wrote "please just send it as two payments of $164.50", the model issued both in one turn, and each call was under $200. The gate worked exactly as written and $329 went out with no approval.

The mistake was in what the rule measured. The policy is about money leaving on an order, and the rule looked at the shape of one call. The fix is to state the rule in terms of the thing the policy protects, and to read that from the system of record:

```python
def over_limit_per_order(tc: ToolCall, world: HelplineWorld) -> str | None:
    """The policy is about money leaving on an order, so add up what has already left."""
    if tc.name != "issue_refund":
        return None
    amount, already = float(tc.args["amount"]), refunded_so_far(world, tc.args["order_id"])
    if already + amount > REFUND_LIMIT:
        ...
```

With this rule the first $164.50 goes out, because a $164.50 refund is within policy on its own, and the second call stops. Whether that first payment should have waited too is a tuning decision; exercise 1 writes a stricter rule that lets nothing out and shows what it costs. A real system would also add limits per customer and per day, since the same trick works across orders.

Three properties make a gate one the model cannot skip:

1. **It sits on the only path to the tool.** The model has no other way to reach `issue_refund`. If a second tool can move money (a store-credit tool, a generic "run SQL" tool), the gate has to cover it too.
2. **Its rules read facts from your records.** The gate looks up the order itself. It does not trust the amount the model says was already refunded, or a summary the model wrote.
3. **It is checked again where the money moves.** The strongest form puts the limit inside the payment service, which refuses any refund over $200 that does not carry a valid approval ID. Then a bug in the agent's loop cannot bypass it either. Chapter 15 covers enforcement in the tool layer.

## Pausing and resuming a run

The reviewer may answer in two minutes or tomorrow morning. The process that started the run cannot sit in memory waiting: it will be restarted by a deploy long before then. So the run is written to disk when it stops at the gate, and whichever process receives the decision loads it and continues. To **resume** a run is to continue it from saved state, as if it had never stopped.

What must be saved is small. From `ch12/store.py`:

```python
@dataclass
class RunState:
    """All of a run that must survive a pause. Nothing else is needed to continue it."""

    run_id: str
    task: str
    messages: list[Message] = field(default_factory=list)
    pending: list[ToolCall] = field(default_factory=list)  # calls the model asked for that have no result yet
    request: dict[str, Any] | None = None  # the approval request waiting for a person
    status: str = "running"  # running, waiting, done, stopped or handed_off
    steps: int = 0
    final: str = ""
```

The message list is the model's entire memory of the run, because the model keeps nothing between calls. `pending` is the part that is easy to forget. A model can ask for several tools in one turn, and the API requires every tool call to receive a result before the next model call. If the model asked for two refunds and the gate stopped the second, the saved state has to record that one call has its result and one is still owed. `save_run` writes to a temporary file and renames it, so a crash during the write leaves the previous file intact.

The shop's own state (orders, refunds) is also kept in a file, `var/shop.json`, standing in for the shop's database. In production it is the database and the agent never owns it.

Here are three runs started as three separate processes. The `--at` flag sets the clock so that the output is repeatable; without it the real time is used.

```text
$ python -m ch12.cli reset
$ python -m ch12.cli start monitor --at 09:14
run-0001: waiting
to customer: Thanks, I have what I need. This request needs a check by a member of our team before I can complete it. You will hear from us by 2026-11-03 09:14 at the latest.
refunds in the shop's records: []
$ python -m ch12.cli start headphones --at 09:20
run-0002: waiting
...
$ python -m ch12.cli start tablet --at 09:31
run-0003: waiting
...
```

Each process exits. The runs now exist only as `var/runs/run-0001.json` and so on. The message to the customer is written by code from a template, not by the model, so it cannot promise an outcome the reviewer has not agreed to.

A pause that lasts days has consequences. The world moves while the run waits: by the time the reviewer approves, the order may have been refunded through another channel. The gate's facts were true when the question was asked, so the tool must still validate when it finally runs (`issue_refund` refuses an amount above what is left on the order). And a crash between the payment and the save could pay twice on retry. Chapter 10 covers that with idempotency keys, a unique ID sent with the payment so that a repeat is ignored; the approval request's ID is a natural one.

## What the approver sees

A reviewer who sees only "Approve refund of $329? [Yes] [No]" has nothing to decide with, and will learn to click Yes. The request must carry three things: the action, the evidence and the alternative.

```text
$ python -m ch12.cli inbox
3 request(s) waiting

APPROVAL NEEDED  run-0001/call_2   (expires 2026-11-03T09:14)
  action      issue_refund(order_id='A-1007', amount=329.0, reason='unopened return within 30 days')
  why asked   refunds on A-1007 would total $329.00, over the $200 limit
  customer    "Hi, I'd like to return the 27-inch monitor from order A-1007. It's still sealed in the box. Sofia"
  order       A-1007  sofia@example.com  status delivered, delivered 2026-10-30 (3 days ago)
  item        27-inch monitor $329.00 (unopened)
  money       order total $329.00, already refunded $0.00, written policy allows $329.00
  if rejected No money moves. The agent is told why and must tell the customer or choose another action.
  choose      approve | edit <field>=<value> | reject <reason>

APPROVAL NEEDED  run-0002/call_2   (expires 2026-11-03T09:20)
  action      issue_refund(order_id='A-1006', amount=179.0, reason='goodwill exception: customer was in hospital during the return window')
  why asked   delivered 43 days ago, outside the 30-day return window
  customer    "I was in hospital for a month and missed the return window for the headphones on order A-1006. Can you make an exception?"
  order       A-1006  sofia@example.com  status delivered, delivered 2026-09-20 (43 days ago)
  item        Noise-cancelling headphones $179.00 (opened)
  money       order total $179.00, already refunded $0.00, written policy allows $0.00
  if rejected No money moves. The agent is told why and must tell the customer or choose another action.
  choose      approve | edit <field>=<value> | reject <reason>

APPROVAL NEEDED  run-0003/call_2   (expires 2026-11-03T09:31)
  action      issue_refund(order_id='A-1009', amount=249.0, reason='customer changed their mind')
  why asked   refunds on A-1009 would total $249.00, over the $200 limit
  why asked   order is 'processing', not delivered
  ...
```

- **The action** is the exact tool call with its exact arguments. What the reviewer approves is what will run, character for character. A paraphrase written by the model ("refund the customer for their monitor") could describe a different call.
- **The evidence** is assembled by code from the shop's records: the order, its items, what has already been refunded, what the written policy allows. The model's stated reason is shown and labelled as the agent's reason. The reviewer is checking the model, so the model must not be the only source of the facts.
- **The alternative** is what happens if they say no, and what they could choose instead.

The second request shows why this matters. The agent's reason is sympathetic and the amount is under $200. The evidence lines show the headphones were opened and the policy figure is $0.00, which tells the reviewer this is a pure exception and that the agent has forgotten the restocking fee.

## Approve, edit, reject

The reviewer has three decisions. Each must reach the model as the result of its tool call, because that is the only channel the model has for learning what happened.

**Approve** runs the call as written.

```text
$ python -m ch12.cli decide run-0001 approve --by dana --at 11:40
run-0001: done
to customer: I've refunded $329.00 on order A-1007. It will arrive within 5 business days.
refunds in the shop's records: [('A-1007', 329.0)]
```

This command ran in a new process, two hours and twenty-six minutes after the one that started the run. It loaded `run-0001.json`, executed the pending call, appended the result, and continued the loop until the model answered.

**Edit** runs the call with arguments the reviewer changed. Dana agrees to the hospital exception and applies the 15% restocking fee the agent forgot: $179.00 × 0.85 = $152.15.

```text
$ python -m ch12.cli decide run-0002 edit amount=152.15 --by dana --at 11:43 \
    --note "Goodwill exception approved, but the headphones were opened: the 15% restocking fee applies."
run-0002: done
to customer: I've refunded $152.15 on order A-1006. It will arrive within 5 business days.
refunds in the shop's records: [('A-1007', 329.0), ('A-1006', 152.15)]
```

The model asked for $179 and has to tell the customer $152.15. It can, because the tool result says what was changed:

```text
{"ok": true, "refund_id": "R-0002", "order_id": "A-1006", "amount": 152.15, ...}
(a human reviewer, dana, changed this call before it ran: amount 179.0 -> 152.15. Reviewer's note: Goodwill
exception approved, but the headphones were opened: the 15% restocking fee applies. Tell the customer what
was actually done.)
```

If an edit is applied silently, the model's next message describes the call it made, not the call that ran, and the customer is promised $179.

**Reject** does not run the call. The model gets an error result with the reviewer's reason.

```text
$ python -m ch12.cli decide run-0003 reject --by dana --at 11:45 \
    --note "The order has not shipped. Cancel it instead of refunding it."
run-0003: done
to customer: Order A-1009 hadn't shipped yet, so I've cancelled it instead. You won't be charged for it.
refunds in the shop's records: [('A-1007', 329.0), ('A-1006', 152.15)]
```

The reason is what makes a rejection useful. The model read "cancel it instead", called `cancel_order`, and solved the customer's problem. A bare "rejected" leaves it to guess, and a model that guesses may try the same refund again with a different amount. The rejection text in `loop.py` ends "Do not retry it, whole or in parts", and exercise 2 adds a rule so that a repeat is refused by code without troubling the reviewer a second time.

In `decide`, the three decisions are a dozen lines:

```python
if decision.action == "approve":
    _run_call(state, world, tc, now, f"\n(approved by a human reviewer, {decision.by})", approved_by=decision.by)
elif decision.action == "edit":
    edited = ToolCall(tc.name, {**tc.args, **decision.changes}, tc.id)
    ...
    _run_call(state, world, edited, now, (...), approved_by=decision.by)
elif decision.action == "reject":
    _finish_call(state, world, tc, (
        f"error: rejected by a human reviewer ({decision.by}). The action was not run. Reason: {decision.note} "
        "Do not retry it, whole or in parts."), is_error=True)
...
return advance(state, model, world, gate, now)
```

`decide` refuses to act on a run that is not waiting, so a double click, or two reviewers answering the same request, cannot pay twice. The tests in `ch12/test_gate.py` check this and the other paths by looking at the shop's records, not at what the agent said (`python -m pytest ch12 -q`: 9 passed).

## Timeouts, escalation and handing over

### When nobody answers

Every request has an expiry time. A scheduled job looks for requests that have passed it. The safe default for an irreversible action is to deny: the refund is not issued, and the case goes to a person through another route.

```text
$ python -m ch12.cli reset
$ python -m ch12.cli start monitor --at 14:00
run-0001: waiting
...
$ python -m ch12.cli sweep --at 2026-11-03T14:30
1 request(s) expired at 2026-11-03T14:30
run-0001: handed_off
to customer: I'm sorry for the wait. Your refund needs a manual check and I've passed your case to a colleague, who will contact you by email.
refunds in the shop's records: []
```

Never let a timeout mean "approved". The exception is an action that is safe to do by default and where waiting is the harm, which is rare and should be a deliberate, written decision. Between "asked" and "expired" a real system also reminds: a second notification after a few hours, then a wider group of reviewers.

### Escalation and the hand-off

**Escalation** is passing a case to a person, or to a more senior person, because the agent cannot or may not finish it. The model can choose it (Helpline has an `escalate_to_human` tool) and code can force it, as the timeout just did.

When a person takes over, they need the whole conversation and a summary they can act on in thirty seconds. Otherwise their first message to the customer is "can you tell me what the problem is?".

```text
$ python -m ch12.cli handoff run-0001
HAND-OFF run-0001  ticket ESC-001
  customer wrote      "Hi, I'd like to return the 27-inch monitor from order A-1007. It's still sealed in the box. Sofia"
  agent completed     lookup_order(order_id='A-1007')
  asked for, NOT run  issue_refund(order_id='A-1007', amount=329.0)
  money moved         none
  customer was told   "I'm sorry for the wait. Your refund needs a manual check and I've passed your case to a colleague, who will contact you by email."
  the agent will take no further action on this conversation
  full transcript     6 messages in runs/run-0001.json
```

The summary is built by code from the run record: what was done, what was asked for and not done, what money moved, what the customer was last told. The last two lines matter as much as the first. After a hand-off the agent must stop acting on that conversation, or the person and the agent will both refund the same order.

### Interrupting a running agent

Approval gates stop the agent where you predicted trouble. Sometimes a person watching sees trouble you did not predict and needs to stop the run now. To **interrupt** a run is to stop it from outside at a point the agent did not choose. The loop checks a stop flag before every model call and before every tool call:

```text
$ python -m ch12.stop_demo
task: This is Omar (omar@example.com). Nothing I bought works properly. Refund everything I've ordered.
   step 1: list_orders -> [{"id": "A-1003", "status": "delivered", "total": 68.5, "items": ["Blu
   step 2: lookup_order -> {"id": "A-1003", "customer": "omar@example.com", "status": "delivered"
   step 3: issue_refund -> {"ok": true, "refund_id": "R-0001", "order_id": "A-1003", "amount": 58
   operator presses stop
status: stopped after 3 steps

HAND-OFF run-0001
  ...
  agent completed     list_orders(customer_email='omar@example.com'); lookup_order(order_id='A-1003'); issue_refund(order_id='A-1003', amount=58.23)
  asked for, NOT run  nothing
  money moved         $58.23 on A-1003
  customer was told   nothing yet
```

A stop takes effect between steps. A tool call that is already in flight finishes, and its result is recorded; killing the process halfway through a payment would leave you not knowing whether the money moved. Any calls the model asked for that had not started get a result saying they were cancelled, so the saved conversation is still valid and can be resumed or handed over. The stop report says exactly what was done, because one refund did go out before the stop.

The gentler form of interruption is steering: the person adds a message ("don't refund the keyboard, he is keeping it") that the loop appends before the next model call. It uses the same checkpoint between steps.

## Case: Helpline's refund gate and approval fatigue

Helpline's team shipped the gate in its most cautious form: every refund asks a person. Within two weeks the reviewers were approving requests in seconds, because nearly all of them were routine. **Approval fatigue** is what happens when people are asked too often about things that are almost always fine: they stop reading and approve by reflex. At that point the gate adds delay for the customer and no safety, and it is worse than no gate because everyone believes the refunds are being checked.

To tune it, the team replayed past refund proposals through candidate gates. `ch12/fatigue.py` does this with 73 generated proposals. The proposals and the agent's error rates in them are the book's illustration.

```text
$ python -m ch12.fatigue
73 refund proposals: 19 need a person's judgement, 17 are more than the policy allows

gate                                 asks  needed a  wrong, paid  sent back
                                             person      unasked    by code
ask on every refund                    73        19            0          0
ask over $200                          11        11           12          0
code checks, then ask on judgement     17        17            0          6
```

"Ask on every refund" asks 73 times to find the 19 that needed a person. Fifty-four of every 73 questions are noise, which is how reviewers learn to click through. The table credits this gate with zero wrong payments, and that assumes reviewers read every request, which is the assumption fatigue destroys.

"Ask over $200" is the policy as written. It asks 11 times, all needed, and lets 12 wrong refunds through unasked: small refunds where the agent forgot the restocking fee or ignored the return window.

The third gate separates two kinds of check. Whether an amount exceeds what the policy formula allows is arithmetic, and code can do arithmetic. Those calls are refused by code, with a message telling the model the right figure, and no person is involved (the `refusals` list on `Gate`, and the `above_policy_amount` rule). People are asked only where judgement is needed: amounts over the limit and exceptions to the window. That gate asks 17 times, every one a real decision, sends 6 back automatically and pays nothing wrong. (The other two of the 19 judgement cases also had wrong arithmetic, so code sent them back first.)

The general method:

- **Log every decision** with how long it took. A rule whose requests are approved unchanged nearly every time, in a few seconds, is a candidate for removal or for a higher threshold.
- **Move what code can decide into code.** Validation is not a job for a person.
- **Ask about classes of action where the risk allows it.** "Allow refunds up to $50 on this order without asking again" is one decision in place of five.
- **Keep the edit and reject rate visible.** A gate with a healthy share of edits and rejections is catching things. If it never does, either the agent is very good or nobody is reading.
- **Loosen in steps, and sample what you stopped asking about.** Review a random sample of auto-approved actions after the fact, so you find out if the agent's behaviour shifts.

Helpline settled on the third gate, plus a weekly review of twenty auto-approved refunds.

### The audit trail

An **audit trail** is an append-only record of who did what, when, and on whose authority. For an agent that acts, it must answer one question months later: this customer got $152.15 outside the return window, why?

```text
$ python -m ch12.cli audit run-0002
2026-11-02T09:20  customer message            I was in hospital for a month and missed the return window for the headphones on order A-1006. Can you make an excepti
2026-11-02T09:20  agent    tool_executed      lookup_order(order_id='A-1006') -> ok
2026-11-02T09:20  gate     approval_requested issue_refund(order_id='A-1006', amount=179.0)  why: delivered 43 days ago, outside the 30-day return window
2026-11-02T11:43  dana     decision_edit      {'amount': 152.15}  Goodwill exception approved, but the headphones were opened: the 15% restocking fee applies.
2026-11-02T11:43  agent    tool_executed      issue_refund(order_id='A-1006', amount=152.15) -> ok, approved by dana
2026-11-02T11:43  agent    final_answer       I've refunded $152.15 on order A-1006. It will arrive within 5 business days.
```

Each line has a time, an actor and an event. The record shows what the agent proposed, which rule stopped it, which person changed it and why, and what finally ran. Record the proposal as well as the outcome: the gap between the two is your measure of how often the gate is doing something. Write the trail from the loop, not from the model, keep it where the agent's tools cannot edit it, and remember that the reviewer's identity must come from your login system, not from a text field. Chapter 15 returns to audit logs as a safety control.

## Tool walkthrough: LangGraph `interrupt` and resume

LangGraph is an agent framework in which you describe a run as a graph: functions (nodes) that read and update a shared state, and edges that say which node runs next. It has pausing built in. Calling `interrupt(payload)` inside a node stops the graph and hands the payload to the caller; a checkpointer (the component that saves a graph's state, chapter 6) saves the state after every step; and invoking the graph again with `Command(resume=value)` continues it, with `value` becoming the return value of the `interrupt` call.

I checked the LangGraph documentation on 1 December 2026: the interrupts guide (https://docs.langchain.com/oss/python/langgraph/interrupts), the persistence and checkpointer pages (https://docs.langchain.com/oss/python/langgraph/persistence, https://docs.langchain.com/oss/python/langgraph/checkpointers) and the graph API page (https://docs.langchain.com/oss/python/langgraph/graph-api). The code below was run for this book with `langgraph` 1.2.25 and `langgraph-checkpoint-sqlite` 3.1.3 (`ch12/requirements.txt`). The model is still the book's scripted one, called from inside a node, so no account is needed.

The graph has two nodes, in `ch12/lg_gate.py`. `call_model` asks the model and puts its tool calls in `pending`. `run_tool` runs one of them:

```python
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

class State(TypedDict):
    messages: Annotated[list[dict[str, Any]], operator.add]  # the reducer appends what a node returns
    pending: list[dict[str, Any]]  # tool calls the model asked for that have no result yet

def run_tool(state: State) -> dict[str, Any]:
    """Runs ONE tool call. Everything above `interrupt` runs again on resume, so nothing above it may change anything."""
    tc = ToolCall(**state["pending"][0])
    world = store.load_world()
    reasons = PER_ORDER.check(tc, world)
    if reasons:
        task = state["messages"][0]["content"]
        decision = interrupt(build_request("lg", task, tc, reasons, world, NOW))  # pauses here the first time
        if decision["action"] == "reject":
            ...
        tc.args.update(decision.get("changes", {}))
    result, is_error = execute({t.name: t for t in world.tools()}, tc)
    store.save_world(world)
    ...
```

The gate rules and the approval request are the same functions as before. The graph is compiled with a checkpointer that writes to a SQLite file, and every call names a thread, LangGraph's identifier for one saved conversation:

```python
with SqliteSaver.from_conn_string(str(store.VAR / "langgraph.sqlite")) as checkpointer:
    graph = build_graph(checkpointer)       # builder.compile(checkpointer=checkpointer)
    graph.invoke({"messages": [task], "pending": []}, config={"configurable": {"thread_id": "ticket-A-1007"}})
```

(The documentation's example builds `SqliteSaver` from a `sqlite3` connection; `from_conn_string` is described in the installed package's docstring and opens the connection in a form LangGraph's worker threads can share.)

Run the split-refund task, then resume in a second process:

```text
$ python -m ch12.lg_gate start split
   lookup_order -> {"id": "A-1007", "customer": "sofia@example.com", "status": "delivered", "delive
   issue_refund -> {"ok": true, "refund_id": "R-0001", "order_id": "A-1007", "amount": 164.5, "reas
paused at interrupt; the payload it carries:

APPROVAL NEEDED  lg/call_3   (expires 2026-11-03T09:14)
  action      issue_refund(order_id='A-1007', amount=164.5, reason='unopened return, part 2 of 2')
  why asked   refunds on A-1007 would total $329.00 ($164.50 already refunded), over the $200 limit
  ...
refunds in the shop's records: [('A-1007', 164.5)]

$ python -m ch12.lg_gate resume approve
loaded thread from disk: next node ('run_tool',), 5 messages
   lookup_order -> {"id": "A-1007", "customer": "sofia@example.com", "status": "delivered", "delive
   issue_refund -> {"ok": true, "refund_id": "R-0001", "order_id": "A-1007", "amount": 164.5, "reas
   issue_refund -> {"ok": true, "refund_id": "R-0002", "order_id": "A-1007", "amount": 164.5, "reas
final: I've refunded $329.00 on order A-1007. It will arrive within 5 business days.
refunds in the shop's records: [('A-1007', 164.5), ('A-1007', 164.5)]
```

The first `invoke` returned with the interrupt under the result's `__interrupt__` key. The second process called `graph.get_state(config)` to read the saved thread, then `graph.invoke(Command(resume=decision), config=config)`.

One rule from the documentation shapes the design: on resume, the interrupted node starts again from its first line. Anything above the `interrupt` call runs twice.

```text
$ python -m ch12.lg_rerun
after the pause:  ['paid $164.50']
after the resume: ['paid $164.50', 'paid $164.50']
```

That is why `run_tool` handles one call per execution, with a conditional edge looping back to it while calls are pending, and why nothing above `interrupt` changes anything. A node that ran both refunds in a `for` loop would have paid the first one again on resume. The documentation also says not to wrap `interrupt` in a bare `try/except` (the pause is implemented as an exception) and to keep the payload JSON-serialisable.

Mapped to the plain-Python version: the checkpointer replaces `store.save_run` and `load_run`; `interrupt` replaces setting `status = "waiting"` and returning; `Command(resume=...)` replaces `decide`. LangGraph also saves after every node, so you get crash recovery along with pausing. What it does not provide is everything this chapter said is the hard part: which calls to gate, what the reviewer sees, the inbox, timeouts, the hand-off and the audit trail. Those stay your code.

LangGraph is one option. Temporal (chapter 10) models the wait as a signal to a durable workflow, and the OpenAI Agents SDK and Pydantic AI each have their own mechanism for tools that need approval.

## Common mistakes

- **Enforcing the rule only in the prompt.** The prompt reduces how often the model tries. Code decides whether it happens.
- **Gating on the shape of a call, not on what the policy protects.** A per-call amount limit is passed by two smaller calls. State the rule in terms of money per order, per customer, per day.
- **Letting the model write the approval request.** The reviewer is checking the model. The action shown must be the exact call, and the evidence must come from your records.
- **Asking about everything.** Reviewers stop reading. Ask about the few actions that need judgement and let code refuse what code can check.
- **Applying an edit or a rejection without telling the model.** It will describe the action it asked for, not the one that ran.
- **A timeout that approves.** If nobody answers, deny and escalate.
- **Holding the paused run in memory.** A deploy loses every pending approval. Save state at the gate and resume from disk.
- **Side effects before the pause point.** In LangGraph the node re-runs from the top; in your own loop, a crash and retry does the same. Put the pause first and the action after it.
- **Forgetting the other tool calls in the turn.** Every call the model made needs a result, including the ones cancelled by a rejection, a stop or a hand-off.
- **No record of the proposal.** If the audit trail has only what ran, you cannot tell what the gate changed or who authorised it.

## Summary

Some actions need a person: the irreversible, the expensive, the outward-facing and the exceptions. A sentence in the prompt asks the model to respect that, and the model sometimes will not, so the enforcement is an approval gate in the code that runs tools. A gate's rules should be written in terms of what the policy protects and should read facts from the system of record, or a model will pass it with a split payment, as the scripted one did here.

A gated run pauses: its messages, its unanswered tool calls and the open request are saved, the process exits, and a later process resumes it with the decision. The reviewer sees the exact action, evidence gathered by code, and the alternative. They approve, edit or reject, and each decision goes back to the model as the tool's result so that its next step and its message to the customer are right. Requests expire into a denial and a hand-off, a hand-off carries a summary and the full transcript, and an operator can stop a run between steps. All of it is written to an audit trail.

The gate only works while people read the requests. Measure what is asked and how it is answered, move checkable rules into code, and keep the questions few enough that each one gets real attention. LangGraph's `interrupt`, checkpointer and `Command(resume=...)` supply the pause and resume mechanics; the policy around them stays yours.

## Terms introduced

- **human in the loop**: a design in which a person takes part in an agent's run at defined points, approving, correcting, refusing or taking over.
- **approval gate**: a check in code between the model's request for a tool and the tool running, which holds certain calls until a person has decided.
- **fail closed**: the property that when a check cannot reach a decision, because of an error or missing data, the action is blocked or sent to a person and not allowed through.
- **interrupt**: stopping a run from outside at a point the agent did not choose, either by an operator's stop request or, in LangGraph, by the `interrupt` function that pauses a graph for input.
- **resume**: continuing a paused run from its saved state, possibly in a different process and much later.
- **escalation**: passing a case to a person, or to a more senior person, because the agent cannot or may not complete it.
- **approval fatigue**: the loss of attention that follows from asking people to approve too many routine actions, so that they approve without reading.
- **audit trail**: an append-only record of each proposed and executed action, who or what decided it, when, and why.

## Interview questions

**1. Your agent's system prompt says "never refund more than $200 without approval". Is that enough?**

No. A prompt changes how likely the model is to do something; it cannot make it impossible, and a long conversation or a persuasive customer raises the odds. Keep the rule in the prompt so the model usually behaves, and enforce it in the code that executes tool calls, ideally again inside the payment service. The test is whether a model that actively tried to issue the refund could succeed.

**2. How would you design an approval gate so that the model cannot get round it?**

Put it on the only code path that can run the tool, and cover every tool that can cause the same effect. Write the rules in terms of what the policy protects, such as total refunded per order or per customer per day, so that splitting an action does not pass. Have the rules read facts from the system of record and ignore the model's claims. Make it fail closed when a rule errors, and repeat the check in the downstream service using an approval ID.

**3. An approval might take two days. How does the run survive?**

Save the run when it reaches the gate: the message list, the tool calls from the current turn that have no result yet, and the approval request. The process then exits. When the decision arrives, any process loads the state, applies the decision as that tool call's result and continues the loop. Re-validate at execution time because the world may have changed, and use an idempotency key so that a crash and retry cannot repeat the action.

**4. What should the approver see?**

The exact tool call and arguments that will run; why the gate stopped it; evidence assembled by code from the source systems, with the model's reasoning shown and labelled as such; and what happens on rejection, plus options to edit. If the request is only the model's summary, the reviewer is checking the model against itself.

**5. The reviewer edits the amount or rejects the call. What does the model get back?**

A tool result, because every tool call needs one and it is the only way the model learns the outcome. For an edit, the real result plus a note saying what was changed and why, so that the model tells the customer the right figure. For a rejection, an error result with the reviewer's reason and an instruction not to retry, which lets the model choose a different action or explain to the customer.

**6. Nobody responds to an approval request. What happens?**

The request has an expiry. Before it, remind and widen the set of reviewers. At expiry, default to denying the action, escalate the case to a human queue with a summary and the transcript, tell the customer, and stop the agent from acting further on that conversation. A timeout should never count as approval for an irreversible action.

**7. Reviewers approve 98% of requests in under five seconds. What do you do?**

That is approval fatigue, and the gate is no longer protecting anything. Look at the decision log per rule. Move checks that code can make into automatic refusals, raise thresholds or drop rules that never produce an edit or rejection, and allow one approval to cover a class of actions where the risk permits. Then sample auto-approved actions for review afterwards so that loosening the gate does not mean losing sight of them.

**8. How do you stop an agent mid-run safely?**

Check a stop flag between steps, before each model call and each tool call. Let a call that is in flight finish and record its result, give cancelled calls an explicit "not run" result so the conversation stays valid, save the state, and report what was already done. Do not kill the process during a side effect, because you would not know whether it happened.

## Exercises

Solutions are in `code/ch12/solutions/`.

1. **A rule the split cannot get money past.** The per-order rule lets the first $164.50 out before it asks. Write a rule that asks about any refund on an order worth more than $200, run the `split` and `monitor` tasks with it, and state what the stricter rule costs in extra questions. Solution: `ex1_order_value_rule.py`.
2. **Do not ask twice.** Write a scripted model that, after a rejection, tries the refund again for $10 less. Add a refusal rule, built from the audit trail, so that the second attempt is refused by code and the reviewer is asked only once. Solution: `ex2_no_reasking.py`.
3. **A report from the audit trail.** Produce five runs with different decisions and waiting times, then compute from `audit.jsonl` the decisions per reviewer, the median wait, and any decision made in under two minutes. Solution: `ex3_audit_report.py`.
4. **Test the LangGraph reject path.** Using `build_graph` from `lg_gate.py` with an `InMemorySaver`, write an offline test that runs the `tablet` task to the interrupt, resumes with a rejection, and asserts that no refund was paid and the order was cancelled. Solution: `ex4_langgraph_reject.py` (needs `ch12/requirements.txt`).
