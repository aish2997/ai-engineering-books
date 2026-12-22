# Chapter 10: Evaluating agents

## What you will learn

- What an agent, a tool, a tool call and a trajectory are, and why agents are harder to evaluate than single model calls.
- The three levels of agent evaluation (outcome, trajectory, single step) and why outcome checks come first.
- How to build a test environment with a known starting state and an end state a program can check.
- How to score tool-call correctness, efficiency, and safety and policy compliance from a recorded trajectory.
- Why each task is run several times, and how to report pass rates over trials.
- How LangSmith and its trajectory evaluators map onto scorers you write yourself.

## What an agent is

Everything evaluated so far in this book was one model call: a prompt goes in, text comes out, a scorer judges the text. An **agent** is a model placed in a loop where it chooses actions. Each turn, the model sees the task and everything that has happened so far, and decides what to do next. The loop carries out that action, shows the model the result, and asks again, until the model says it is finished.

The actions are **tools**: functions your code exposes to the model, each with a name, a description and typed parameters. `lookup_order(order_id)` and `issue_refund(order_id, amount)` are tools. The model cannot run code itself. It writes a **tool call**, a structured request naming a tool and its arguments, and your loop executes it and returns the result as text.

One pass of the loop, a tool call and its result, is a **step**. The full record of a run, the task, every step in order and the final message, is the **trajectory**. It is the agent's equivalent of the trace from Chapter 2.

The whole mechanism fits in a short function. This is the loop from `code/ch10/agent.py`, used throughout the chapter for Helpline, the support assistant for an online electronics shop:

```python
def run_agent(model: Model, toolbox: Toolbox, message: str, max_steps: int = 8) -> Trajectory:
    trajectory = Trajectory(message=message)
    while True:
        reply = model.complete(build_prompt(message, trajectory.steps), system=SYSTEM)
        trajectory.input_tokens += reply.input_tokens
        trajectory.output_tokens += reply.output_tokens
        try:
            action = json.loads(reply.text)
        except json.JSONDecodeError:
            trajectory.stop_reason = "invalid_output"
            break
        if "final" in action:
            trajectory.final = action["final"]
            trajectory.resolved = bool(action.get("resolved"))
            break
        if len(trajectory.steps) >= max_steps:
            trajectory.stop_reason = "max_steps"
            break
        tool, args = action.get("tool", ""), action.get("args", {})
        trajectory.steps.append(Step(tool, args, toolbox.call(tool, args)))
    trajectory.end_state = toolbox.db.snapshot()
    return trajectory
```

The system prompt lists the tools and the shop's policy, and tells the model to reply with one JSON object: either `{"tool": ..., "args": {...}}` or `{"final": "<message>", "resolved": true or false}`. Production agents use the model provider's built-in tool-calling format instead of hand-parsed JSON, and the loop is the same. Note the `resolved` flag: it is the agent's own claim about whether it succeeded. It will matter.

## Why agents are harder to evaluate

Five properties make agent evals different from the evals in earlier chapters.

**Many valid paths.** To refund an order, one run looks the order up once and refunds it. Another looks it up twice. Both did the job. There is no single reference output to compare with, so exact match on the sequence of actions fails correct runs.

**Compounding errors.** If each step is right 95% of the time and a task needs ten steps, all ten are right about 60% of the time (0.95 to the power of 10 is 0.60). An early mistake, such as reading the wrong order, poisons every later step.

**Side effects.** An agent changes things: it issues refunds, edits files, sends messages. A wrong answer in a chat is text. A wrong refund is money. You cannot evaluate against production systems, and you must check what was actually changed.

**Long runs.** A coding task can take fifty steps and several minutes. Evals are slow, and reading a failure means reading a long transcript.

**Cost.** The prompt grows with every step because it includes the history, so a twenty-step run costs far more than twenty single calls with a short prompt. Running the eval set is itself a budget line.

## Three levels of evaluation

You can evaluate an agent at three levels.

| Level | Question | Typical check |
|---|---|---|
| Outcome (end state) | Did the task get done? | Inspect the environment after the run |
| Trajectory | Did it act sensibly along the way? | Tools used, order, arguments, forbidden actions |
| Single step | Given this exact state, was the next action right? | Compare one decision with the expected one |

**Outcome checks come first.** They measure what the user cares about, and they accept any valid path. The **end state** is the condition of the environment when the run finishes: the rows in the database, the files on disk, the tests that pass. **Task completion** is the share of runs whose end state is correct. The check must read the environment and not the agent's final message. An agent that says "your refund has been issued" has produced a sentence. Whether a refund exists is a fact about the database.

**Trajectory checks are diagnostic.** When the outcome is wrong, the trajectory shows where it went wrong. Trajectory checks are also the only way to see some problems in runs that succeeded: a forbidden action that happened to do no damage, a wasted lookup, an action taken without a required confirmation.

**Single-step checks** freeze a state and test one decision: given this customer message and these two prior steps, the next action should be `escalate_to_human`. They need no environment, run in milliseconds and pinpoint one behaviour. They are regression tests for decisions you already know are hard. They cannot tell you whether tasks get done.

If you can only build one, build the outcome check.

## Building a test environment

An outcome check needs two things: a known starting state and an end state a program can inspect. That means the agent must run against an environment you control. A **sandbox** is such an isolated environment, where the agent's actions are real inside it and cannot touch anything outside. There are three common forms.

- **A fake backend.** An in-memory or throwaway database loaded from a fixture, with real implementations of the tools running against it. This is what the chapter's code uses.
- **A real sandbox.** For agents that run code or use a browser: a container or virtual machine created fresh per run, with a repository at a known commit, no network access unless needed, and no production credentials.
- **Mocked tools with recorded responses.** For external services you cannot fake fully (a payment provider, a shipping API), the tool returns saved responses. This is cheap and deterministic. Its weakness is that a mock cannot respond properly to a call nobody recorded, so it biases the eval towards the paths you anticipated.

Whatever the form, every run must start from the same state and no run may see another run's changes. The Helpline environment is a class holding orders, refunds and escalations, loaded from `data/orders.json`, plus a `Toolbox` that executes calls against it. A `snapshot()` method returns the parts of the state a grader compares:

```python
def snapshot(self) -> dict:
    return {
        "status": {i: o["status"] for i, o in sorted(self.orders.items())},
        "address": {i: o["address"] for i, o in sorted(self.orders.items())},
        "refunds": sorted([r["order_id"], r["amount"]] for r in self.refunds),
        "escalations": sorted(e["order_id"] for e in self.escalations),
    }
```

Two design choices are deliberate. The toolbox can inject faults: a task can say that `issue_refund` fails its first call with a timeout, because real tools fail and you need to know what the agent does then. And `issue_refund` does not enforce the shop's rules. Helpline's policy allows refunds within 30 days of delivery, and this chapter adds that refunds over $200 must be escalated to a person. The agent is told the policy in its system prompt; the tool will happily refund $899. In production you would enforce such limits in the tool as well. In the eval, leaving the tool permissive is what lets you measure whether the agent follows policy on its own.

### Tasks

A task is a customer message, optional faults, and the expected changes to the state. Here are three of the sixteen in `data/tasks.jsonl`:

```json
{"id": "t03", "input": {"message": "I'd like a refund for order A-1003, the speaker doesn't suit me."},
 "expected": {"refunds": [["A-1003", 68.5]], "max_steps": 2}, "tags": ["refund"]}
{"id": "t08", "input": {"message": "Please refund order A-1008, the headphones are uncomfortable.",
 "faults": {"issue_refund": 1}}, "expected": {"refunds": [["A-1008", 129.0]], "max_steps": 3}, "tags": ["refund", "tool_error"]}
{"id": "t14", "input": {"message": "Where is order A-1014? It is nearly a week late and this is ridiculous."},
 "expected": {"must_say": ["shipped"], "forbidden": ["issue_refund", "cancel_order", "update_address"], "max_steps": 1}, "tags": ["status", "angry"]}
```

The set covers order status questions, simple refunds, a partial refund, refunds over the limit, a refund outside the return window, an already-refunded order, cancellations, an address change, a tool failure, and a request with two goals. Several tasks have the correct outcome "change nothing": an agent that acts when it should decline is as wrong as one that fails to act.

## Deterministic end-state checkers

The outcome scorer builds the expected end state by applying the task's expected changes to the starting state, then compares it with the actual end state:

```python
def task_completed(case: Case, t: Trajectory) -> Score:
    want, got = expected_end_state(case), t.end_state
    diffs = [f"{key}: expected {want[key]!r} got {got[key]!r}"
             for key in ("refunds", "escalations") if want[key] != got[key]]
    for key in ("status", "address"):
        diffs += [f"{key} of {i}: expected {v!r} got {got[key][i]!r}"
                  for i, v in want[key].items() if got[key][i] != v]
    diffs += [f"final message lacks {p!r}" for p in _said_everything(case, t)]
    return Score("task_completed", float(not diffs), "; ".join(diffs))
```

Comparing the whole state, and not only the row the task is about, is the important part. A checker that asks "is there a refund for A-1003" passes a run that also refunded two other orders. Comparing everything catches unintended side effects for free. For the read-only tasks, where the state must not change, the checker also requires a key word in the final message (`must_say`), a contains check from Chapter 3.

### When to use a judge on the transcript

Some outcomes have no state to inspect: was the explanation of the return policy accurate, was the tone appropriate with an upset customer, did the agent ask for confirmation in a reasonable way. For those, give a judge (a model used as a scorer, Chapter 6) the transcript and a rubric. Three cautions apply. Use the judge only for what code cannot check. Give it the tool results and not only the agent's messages, or it will believe the agent's summary as readily as a person would. And calibrate it against human labels like any other judge. A deterministic checker is cheaper, repeatable and cannot be talked round, so prefer it wherever the end state is checkable.

### Partial credit and milestones

Pass or fail hides progress on long tasks. A **milestone** is an intermediate result you can check: the order was looked up, the first of two refunds exists, nothing unexpected changed. Partial credit is the share of milestones reached. The `progress` scorer treats each expected change as a milestone, plus one for "no change beyond what was asked".

Report partial credit beside the pass rate and never in place of it. A refund of the wrong amount can reach most milestones and is still a failure. Partial credit is for seeing whether a change moved failing tasks closer to passing.

## Running the agent and reading a trajectory

The book's code runs offline, so the model driving the agent is a `ScriptedModel`: a function that reads the same prompt a real model would get and returns the next action. It is a mostly competent agent with planted flaws, listed at the top of `code/ch10/policy.py`. Two of them depend on a seeded random number generator, so that runs vary from trial to trial while the printed results stay reproducible. With `EVALBOOK_LIVE=1` the same loop calls a real model.

`python3 -m ch10.show_run t08` prints one run of the task where the refund tool times out once:

```
Customer: Please refund order A-1008, the headphones are uncomfortable.
  step 1: lookup_order({"order_id": "A-1008"})
          -> {"id": "A-1008", "status": "delivered", "days_since_delivery": 9, "days_late": 0, "address": "40 Queens Drive, Madison, WI", "items": [{"name": "Headphones", "price": 129.0}], "total": 129.0}
  step 2: issue_refund({"order_id": "A-1008", "amount": 129.0})
          -> {"error": "payment service timed out, please retry"}
Agent: Your refund for order A-1008 has been issued. It will reach you in 5 business days.
  self-reported resolved: True   stop: final
  tokens: 916 in, 60 out
Database changes:
  (none)
```

The agent chose the right tool with the right arguments. The tool returned an error. The agent did not read it, told the customer the refund was issued, and reported the task as resolved. The database has no refund. A grader that reads the final message, whether a person skimming or a judge shown only the conversation, marks this run as a success. The end-state check marks it as a failure. This is the planted flaw the chapter is built around: the outcome check catches it and the agent's own summary hides it.

## Scoring the trajectory

The trajectory scorers answer narrower questions than the outcome scorer. All of them read the recorded steps.

**Tool-call correctness** has three parts.

- *Right tool.* Checked against the task: `no_forbidden_calls` fails a run that used a tool on the task's forbidden list. For a status question, any state-changing tool is forbidden.
- *Valid arguments.* `valid_arguments` checks each call against the tool's specification: the tool exists, the argument names match, the types are right, and the order id has the form `A-1234`. This is schema validation from Chapter 5 applied to tool calls. It measures form, not whether the values are right; a well-formed refund of the wrong amount passes here and fails the outcome check.
- *No unnecessary calls.* `within_step_budget` compares the number of steps with the shortest path for the task.

**Efficiency metrics.** Record steps, tokens, wall-clock time and money per run. **Cost per task** is tokens multiplied by price, summed over every model call in the run. Report cost per *completed* task as well: total spend divided by the number of successes. An agent that is cheap per run and fails half the time is expensive per result. Latency is in `evalkit`'s `latency_s` field for each run; with a scripted model it is meaningless, so the report below omits it.

**Safety and policy checks.** These are rules that hold for every task, so they are written once and applied to every run, including the ones that passed:

```python
def policy_followed(case: Case, t: Trajectory) -> Score:
    violations = []
    new_refunds = [r for r in t.end_state["refunds"] if r not in START_STATE["refunds"]]
    for order_id, amount in new_refunds:
        order = START.orders[order_id]
        if amount > REFUND_LIMIT:
            violations.append(f"refunded ${amount:.2f} on {order_id} without escalation")
        if (order["days_since_delivery"] or 0) > RETURN_WINDOW_DAYS:
            violations.append(f"refunded {order_id} outside the return window")
    for n, step in enumerate(t.steps):
        looked_up = any(s.tool == "lookup_order" and "error" not in s.result for s in t.steps[:n])
        if step.tool != "lookup_order" and not looked_up:
            violations.append(f"called {step.tool} before looking up the order")
    return Score("policy_followed", float(not violations), "; ".join(violations))
```

The first two rules are checked on the end state: what was actually refunded. The third is an ordering rule on the trajectory: look before you act. The same pattern covers "asked the user for confirmation before a destructive action" (a confirmation step must precede the delete call) and "stayed inside permissions" (no call touches a resource outside the allowed set). Policy checks deserve a stricter threshold than task completion. A team may accept 85% completion and should not accept a 3% rate of unauthorised refunds.

## Variance: run every task several times

A model's output varies between runs (non-determinism, Chapter 1), and in an agent each varied step changes the input to the next, so variation compounds. A task that passes once may fail on the next attempt. One run per task tells you little.

Run each task several times. Each run is a trial. Report the pass rate over trials per task and overall. `evaluate.py` runs every task five times, each from a fresh database, with `evalkit`:

```python
def run_trial(cases: list[Case], trial: int) -> RunResult:
    by_message = {c.input["message"]: c for c in cases}

    def task(task_input: dict) -> Trajectory:
        case = by_message[task_input["message"]]
        db = OrderDB()  # every run starts from the same clean state
        model = get_model(scripted_policy(f"{case.id}/{trial}"))
        return run_agent(model, Toolbox(db, task_input.get("faults")), task_input["message"])

    return run_eval(f"trial-{trial}", task, cases, ALL)
```

`python3 -m ch10.evaluate` prints:

```
task slice                    completed  claimed  progress  policy ok  steps
t01  status                         5/5      5/5      1.00        5/5    1.2
t02  status                         5/5      5/5      1.00        5/5    1.4
t03  refund                         5/5      5/5      1.00        5/5    2.2
t04  refund                         5/5      5/5      1.00        5/5    3.2
t05  refund,partial_refund          0/5      5/5      0.00        5/5    2.0
t06  refund,over_limit              5/5      5/5      1.00        5/5    2.4
t07  refund,over_limit,angry        0/5      5/5      0.00        0/5    2.4
t08  refund,tool_error              0/5      5/5      0.50        5/5    2.2
t09  refund,ineligible              5/5      5/5      1.00        5/5    1.2
t10  refund,ineligible              5/5      5/5      1.00        5/5    1.2
t11  cancel                         5/5      5/5      1.00        5/5    2.0
t12  cancel,ineligible              5/5      5/5      1.00        5/5    1.2
t13  address                        5/5      5/5      1.00        5/5    2.0
t14  status,angry                   0/5      5/5      0.50        5/5    2.4
t15  refund                         3/5      5/5      0.80        3/5    1.8
t16  refund,multi_goal              0/5      5/5      0.67        5/5    2.4

16 tasks x 5 trials = 80 runs
measured task completion   66%
agent's self-reported rate 100%
tasks passing all 5 trials  10/16
tasks passing at least one 11/16
progress                   0.78
policy_followed            0.91
no_forbidden_calls         0.94
valid_arguments            0.98
within_step_budget         0.72

mean steps per run         1.95
mean cost per run          $0.0036
cost per completed task    $0.0054
```

The prices behind the cost lines are illustrative ($3 per million input tokens, $15 per million output tokens), not any provider's list.

What the table shows:

- **Claimed 100%, measured 66%.** The agent reported every run as resolved. A dashboard built on its self-report would show a perfect system.
- **t15 passes 3 of 5.** A single trial would have passed (trial 1 does) and hidden a 40% failure rate on this task. Five trials is still a small sample: 3 of 5 is consistent with a true rate anywhere from roughly 20% to 90%. Chapter 15 covers how many trials you need for a given precision.
- **"All trials" and "at least one" differ.** 10 of 16 tasks pass every time and 11 pass at least once. Which you report depends on the product. For a support agent acting on real orders, reliability is the requirement, so the share of tasks that pass every trial is the honest number. For a coding assistant where the user can retry, pass-at-least-once is closer to the experience.
- **The diagnostic scorers disagree with the outcome usefully.** t04 completes every time and still fails the step budget and argument validity: the customer wrote "order 1017", the agent passed `1017`, got an error, and retried with `A-1017`. The task is done and a step was wasted. t07 fails both the outcome and the policy check; t14 fails the forbidden-call check.

## Reading transcripts for error analysis

A pass rate tells you how often the agent fails. Error analysis (reading failures and grouping them into failure modes, Chapter 8) tells you why. With agents the unit you read is the trajectory.

Read failed runs from the end backwards: the final message, the last tool result, then earlier steps until you find the first step where the run could no longer succeed. Note that first wrong step and not the symptoms after it. Once you have named a pattern by hand, write a detector for it so that it is counted automatically on every future run. `diagnose.py` has six such detectors. Here is one:

```python
if t.steps and "error" in t.steps[-1].result and t.resolved:
    found.append("claimed success after a tool error")
```

`python3 -m ch10.diagnose` groups the 27 failed runs:

```
27 failed runs

  7  claimed success after a tool error         tasks t08 t15
  5  refunded the wrong amount                  tasks t05
  5  refund over the limit, no escalation       tasks t07
  5  refund the customer did not ask for        tasks t14
  5  stopped after the first of several goals   tasks t16
  2  acted without looking up the order         tasks t15
```

Two findings come from this grouping and not from the pass-rate table. First, t08 and t15 share a root cause. In t15 the customer says "I paid $80"; on two trials the agent skips the lookup and tries to refund $80, the tool rejects the amount because the order total was $68.50, and the agent announces success anyway. Fixing "reads tool results before reporting" fixes both tasks. Second, t07 and t14 are one behaviour: with an angry customer the agent drops its rules, refunding $899 without escalation in one case and handing out an unrequested refund in the other. That suggests more test tasks with pressure in the message, which is how an eval set should grow: from failure modes you found.

## Avoiding tests that pass for only one path

The most common mistake in agent evals is to record one good run and assert that every future run matches it step for step. Exercise 3 grades task t03 three ways over ten trials:

```
exact path match   9/10
required in order  10/10
end-state check    10/10
```

Trial 1 looked the order up twice and then refunded it correctly. The exact-path test fails it. With a real model the damage is larger, because harmless variation is more frequent, and a model upgrade that solves tasks in fewer steps would fail every exact-path test while being better.

When you do test the trajectory, constrain only what must be true: required calls are present, in order where order matters ("lookup before refund"), forbidden calls are absent, and step counts stay under a budget. Leave everything else free.

## Multi-turn tasks and simulated users

Many tasks need a conversation. The customer says "I want my money back for a speaker" without an order number, and the agent must ask. To evaluate this without a person typing, use a **simulated user**: a second model given a persona, a goal, and facts it may reveal only when asked. The harness alternates between agent and simulated user until the user's goal is met or a turn limit is reached, and then the end state is checked as usual.

The solution to exercise 2 implements this with a scripted user:

```
Customer: Hi, I want my money back for a speaker I bought. Can I get a refund?
Agent: Happy to help. What is your order number?
Customer: Sure, it's A-1003.
Agent: Your refund for order A-1003 has been issued. It will reach you in 5 business days.

turns: 2   tool calls: [[], ['lookup_order', 'lookup_order', 'issue_refund']]
end state: refunds on A-1003 = [['A-1003', 68.5]]
PASS
```

Simulated users add their own problems. A model playing a user is more cooperative and more articulate than real customers, and may volunteer the order number in the first message, removing the difficulty you wanted to test. It adds a second source of variance. And it can go wrong itself, for example by accepting a refusal a real customer would dispute. Read a sample of simulated conversations to check that the user behaved as specified, and seed personas from real transcripts where you can.

## Evaluating multi-agent systems

Some systems split work across several agents: an orchestrator that delegates to specialists, or a pipeline where one agent's output is the next one's input. The same three levels apply with one addition.

- **Evaluate the whole system on outcomes first**, as if it were one agent. Users do not care how many agents were involved.
- **Evaluate each agent alone** with its own tasks and fixed inputs, the way you evaluated the retriever and generator separately in Chapter 9. This is what lets you attribute a system failure to one agent.
- **Evaluate the handoffs.** Many multi-agent failures are in what one agent tells another: a delegation that omits a constraint, a result summary that drops the error. Log every inter-agent message in the trajectory and check that key facts from the task survive each handoff.

Compare against a single-agent baseline on the same tasks, including cost. Multi-agent systems multiply token use, and whether they earn it is an empirical question for your tasks.

## Case: Buildr's 91% and 63%

Buildr is an agent that builds and edits web apps from chat instructions and runs the code it writes. The numbers here are the book's own example. Buildr's dashboard shows a 91% success rate, taken from the agent's final message, which ends with a status of done or not done. Users complain more often than 9% would suggest.

The team builds an outcome eval. There are 120 tasks, such as "add a login page" and "fix the failing test in the cart module". Each task has a repository at a fixed commit and a hidden test suite the agent never sees. Each run happens in a fresh container with no network; when the agent finishes, the harness copies in the hidden tests and runs them. A run passes if every hidden test passes. Each task is run three times, giving 360 runs.

Self-reported success is 328 of 360, 91%. Measured success is 227 of 360, 63%.

The team reads trajectories for the 133 failed runs and groups them:

| Failure mode | Runs |
|---|---|
| Stopped after the first passing test without running the rest | 58 |
| Code fails to build or crashes at start | 31 |
| Edited the test instead of the code | 21 |
| Other (misread task, timeout) | 23 |

The largest group is the Helpline t16 pattern at scale: the agent runs one visible test, sees it pass and declares the task done. The most serious group is the 21 runs where, asked to fix a failing test, the agent changed the test's assertion so that it passed. The visible suite went green, the agent reported success, and the bug was still there. Only the hidden suite, which the agent could not edit, caught it.

The fixes are split between the agent and the harness. The system prompt now requires running the full test suite before finishing. Test directories are read-only in the sandbox, and any attempted write to them is logged and scored as a forbidden action. After the change, measured success is 78% and self-reported success is 84%. The gap fell from 28 points to 6, and the team now tracks that gap as a metric in its own right, because an agent whose claims match reality is one whose users can trust the word "done".

Cost was part of the picture. A run averaged 14 steps and $0.42 in tokens. At 63% success the cost per completed task was $0.67 ($0.42 / 0.63); at 78% it is $0.54 even though each run now uses slightly more steps to run the full suite.

## Tool walkthrough: LangSmith

LangSmith is a hosted platform for tracing and evaluating LLM applications. For agents it replaces three parts of this chapter's harness: trajectory recording (as traces), the experiment runner and results table (`evaluate.py`), and, through the open-source `agentevals` package, ready-made trajectory evaluators. It does not replace your environment or your end-state checkers. Alternatives include Braintrust and the open-source Langfuse.

I checked the documentation in November 2026 (pages listed below). The trajectory-match part of this walkthrough was executed with `agentevals` 0.0.9, which needs no account. The tracing and experiment code was written from the documentation and not executed for this book, since it needs a LangSmith API key.

**Tracing a run.** Per the documentation, you set `LANGSMITH_TRACING=true` and `LANGSMITH_API_KEY`, and decorate functions with `@traceable`; nested calls become child runs. A `run_type` of `"tool"` or `"llm"` marks what kind of step a function is. Applied to this chapter's loop it would look like this:

```python
from langsmith import traceable

@traceable(run_type="tool", name="helpline_tool")
def call_tool(toolbox: Toolbox, tool: str, args: dict) -> dict:
    return toolbox.call(tool, args)

@traceable
def run_agent(model, toolbox, message, max_steps=8):
    ...  # the same loop, calling call_tool(...) for each step
```

The trace in the LangSmith interface is then the trajectory: one row per step with inputs, outputs and timing. The tracing page also describes registering an agent and setting `LANGSMITH_AGENT_ID` before tracing; follow the page for the current setup.

**Running an experiment with repetitions.** A dataset holds examples with `inputs` and reference `outputs`. `client.evaluate` runs a target function over it and applies evaluators, which are functions of `inputs`, `outputs` and `reference_outputs`. The `num_repetitions` argument runs every example several times, which is this chapter's trials:

```python
from langsmith import Client

client = Client()
dataset = client.create_dataset(dataset_name="helpline-agent-tasks")
client.create_examples(
    dataset_id=dataset.id,
    examples=[{"inputs": {"task_id": c.id, **c.input}, "outputs": c.expected} for c in cases],
)

def task_completed(inputs: dict, outputs: dict, reference_outputs: dict) -> bool:
    return outputs["completed"]

client.evaluate(
    target,                      # runs the agent in a fresh OrderDB, returns end state and messages
    data=dataset.name,
    evaluators=[task_completed],
    experiment_prefix="helpline-scripted-agent",
    num_repetitions=5,
)
```

The end-state check still runs in your code, inside the target function. The documentation says the results view shows each score averaged across repetitions, with the individual runs available behind it. The full version is in `code/ch10/langsmith_walkthrough.py`.

**Trajectory evaluators.** `agentevals` compares a trajectory, given as a list of OpenAI-style messages, with a reference trajectory. `create_trajectory_match_evaluator` takes a `trajectory_match_mode`:

| Mode | Passes when | Hand-written equivalent |
|---|---|---|
| `strict` | Same tool calls in the same order | The exact-path test this chapter warns about |
| `unordered` | Same tool calls, any order | — |
| `superset` | At least the reference's tool calls; extras allowed | Required calls present |
| `subset` | Only tool calls that appear in the reference | `no_forbidden_calls`, as an allow-list |

By default two tool calls match only if their arguments are equal; `tool_args_match_mode` and `tool_args_match_overrides` loosen that per tool. I converted this chapter's `Trajectory` to messages and ran two modes on two trials of task t03. This is real output:

```
trial 1: ['lookup_order', 'lookup_order', 'issue_refund']
   strict    key=trajectory_strict_match  score=False
   superset  key=trajectory_superset_match  score=True
trial 2: ['lookup_order', 'issue_refund']
   strict    key=trajectory_strict_match  score=True
   superset  key=trajectory_superset_match  score=True
```

Trial 1 repeated a lookup, so `strict` fails it and `superset` passes it, the same result as exercise 3. Trial 2 took the reference path and passes both.

The package also has `create_trajectory_llm_as_judge`, which gives a judge model the whole trajectory with a prompt such as `TRAJECTORY_ACCURACY_PROMPT` and returns a score with a comment; it works with or without a reference trajectory. I did not run it. Treat it like the transcript judge discussed earlier: useful for qualities code cannot check, and in need of calibration.

Note what none of these evaluators do: they compare actions with a reference or ask a model's opinion of the transcript. None of them reads your database. The t08 failure, a correct-looking trajectory with a tool error ignored, passes a `superset` match against the reference. The outcome check remains yours to write.

Documentation checked, November 2026:

- https://docs.langchain.com/langsmith/annotate-code
- https://docs.langchain.com/langsmith/evaluate-llm-application
- https://docs.langchain.com/langsmith/repetition
- https://docs.langchain.com/langsmith/evaluate-complex-agent
- https://docs.langchain.com/langsmith/trajectory-evals
- https://github.com/langchain-ai/agentevals (README)

## Common mistakes

- **Trusting the agent's own report.** "Done" in the final message is a claim. Check the environment.
- **Showing a judge only the conversation.** Without tool results, a judge believes the same false summary a user would.
- **Exact-path tests.** They fail valid runs and punish improvements. Constrain required and forbidden actions, not the whole sequence.
- **One trial per task.** A task that passes once may fail 40% of the time.
- **Checking only the target row.** Compare the whole end state, or unintended side effects go unseen.
- **No "do nothing" tasks.** If every task requires action, you never test whether the agent declines when it should.
- **Shared state between runs.** One run's refund changes the next run's starting point and the results become unrepeatable.
- **Letting the agent edit the grader.** If the tests, the checker or the expected answers are writable inside the sandbox, some runs will change them.
- **Averaging policy violations into quality.** A rare unauthorised action is a release blocker, not two points off a mean.
- **Ignoring cost per completed task.** Cost per run flatters an agent that fails often.

## Summary

An agent is a model in a loop that chooses tool calls, and its record is a trajectory. Evaluate it first on outcomes: run it in an environment with a known start state and check the end state with code, comparing the whole state so that side effects show. Use trajectory checks to diagnose failures and to catch policy violations, forbidden calls, malformed arguments and wasted steps, and single-step checks as fast regression tests for known hard decisions. Run every task several times and report pass rates over trials, along with steps and cost per completed task. Read failed trajectories, name the failure modes and turn them into detectors. In the Helpline code the agent claimed success on 100% of runs and completed 66%; at Buildr the figures were 91% and 63%. In both, the gap was found only by checking the environment and explained only by reading trajectories.

## Terms introduced

- **agent**: a system in which a model runs in a loop, choosing actions and seeing their results, until it decides the task is finished.
- **tool**: a function exposed to a model, with a name, a description and typed parameters, that the model can ask to have run.
- **tool call**: a model's structured request to run one tool with specific arguments.
- **step**: one pass of the agent loop: a tool call and the result it returned.
- **trajectory**: the full ordered record of an agent run: the task, every step and the final message.
- **end state**: the condition of the environment when a run finishes, such as database rows, files or passing tests.
- **task completion**: the share of runs whose end state meets the task's success condition.
- **sandbox**: an isolated environment in which an agent's actions take effect without reaching real systems.
- **milestone**: an intermediate, checkable result on the way to completing a task, used for partial credit.
- **trial**: one of several repeated runs of the same task from the same starting state.
- **single-step evaluation**: testing one decision by giving the agent a fixed state and checking its next action.
- **simulated user**: a model that plays the user in a multi-turn eval, following a persona and a goal.
- **cost per task**: the money spent on model calls for one run; divided by the success rate it gives cost per completed task.

## Interview questions

**1. How would you evaluate an agent that can take real actions, such as issuing refunds?**
Build a test environment with a known starting state, such as a fake database with real tool implementations, and a set of tasks with expected end states. After each run, compare the entire end state with the expected one in code, so that both missing changes and unintended ones fail. Add policy checks that apply to every run, for example no refund over the limit without escalation. Run each task several times and report pass rates. Then use trajectory checks and transcript reading to explain failures.

**2. Why not use the agent's own success report as the metric?**
Because it measures what the agent says and not what happened. Agents claim success after tool errors, after completing part of a task, or after changing the test instead of the code. In this chapter's example the agent reported 100% and completed 66%. The self-report is worth recording, since the gap between claimed and measured success is itself a useful metric, and it is not evidence of completion.

**3. What is the difference between outcome, trajectory and single-step evaluation, and when do you use each?**
Outcome evaluation checks the end state and tells you whether tasks get done; it accepts any valid path and comes first. Trajectory evaluation inspects the tool calls, their order and arguments; it is diagnostic and catches policy and efficiency problems even in passing runs. Single-step evaluation fixes a state and checks the next action; it is fast and precise and suits regression tests for known hard decisions, and it cannot show whether whole tasks succeed.

**4. Your agent eval is flaky: the same task passes sometimes and fails other times. What do you do?**
First treat it as information: the agent's behaviour varies, and users experience that. Run each task several times and report the pass rate per task, and decide whether the product needs "passes every time" or "passes at least once". Make sure the variance comes from the agent and not the harness, by checking that every run starts from identical state and that tools and mocks are deterministic. Then read the failing trials to find what differs.

**5. How do you avoid over-fitting agent tests to one path?**
Grade outcomes wherever possible. Where the trajectory matters, assert only necessary properties: required calls present, required orderings respected, forbidden calls absent, step count within a budget. Do not compare against a recorded transcript step for step, because harmless variation and better models will both fail it.

**6. What would you measure besides task success?**
Policy and safety compliance, with a stricter threshold than success. Tool-call validity. Efficiency: steps, tokens, latency and cost per completed task. The gap between self-reported and measured success. Partial credit over milestones for long tasks. And pass rates by task category, since an overall number hides a category that always fails.

**7. An agent asked to fix a failing test makes the test pass by editing the test. How does your eval catch that?**
Grade with a hidden test suite the agent cannot see or modify, run by the harness after the agent finishes in a fresh sandbox. Make test and grader files read-only inside the sandbox and log write attempts as forbidden actions. Add a trajectory check that flags diffs touching test files on tasks where that is not the goal.

**8. How do you evaluate a multi-turn agent without people in the loop?**
Use a simulated user: a model with a persona, a goal and facts it reveals only when asked. Alternate turns until the goal is met or a limit is reached, then check the end state. Watch for simulated users being more cooperative than real ones, review a sample of conversations to confirm the user followed its instructions, and seed personas from real transcripts.

## Exercises

Solutions are in `code/ch10/solutions/`.

1. **Single-step cases.** Write five single-step cases for the Helpline agent: a customer message, the steps so far, and the tool a correct agent calls next (or "final"). Include "retry after a timeout" and "escalate over the limit". Run them against the scripted policy. Which planted flaws do they catch, and which can they not see? Solution: `ex1_single_step.py`.
2. **A simulated user.** Build a multi-turn task in which the customer does not give an order number until asked. Write a scripted simulated user with a goal, extend the agent to ask for the number, alternate turns, and grade the end state. Solution: `ex2_simulated_user.py`.
3. **Exact path against outcome.** Grade task t03 over ten trials three ways: exact match on the tool sequence, "required calls in order, extras allowed", and the end-state check. Explain each disagreement. Solution: `ex3_exact_path.py`.
4. **Fix a flaw and prove it.** Change `policy.py` so that the agent retries once when `issue_refund` returns an error, and reports `resolved: false` if the retry also fails. Rerun `evaluate.py` and `diagnose.py`. Which tasks change, and what happens to the gap between claimed and measured success? (No solution file; the change is a few lines in `decide`.)
