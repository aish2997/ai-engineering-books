# Chapter 5: Planning and multi-step work

**What you will learn**

- Why an agent that handles a three-step task well starts to fail at fifteen steps, and what a plan changes.
- The two ways to organise multi-step work, plan-and-execute and ReAct, and how to combine them with a to-do list the agent keeps.
- How to re-plan when a step fails instead of stopping or pressing on.
- Why asking a model to review its own work catches only some errors, and how to verify an answer with code that does not share the model's blind spots.
- How to write completion criteria so that "done" is something your code can check.
- What planning costs in model calls and tokens, and how to measure it.

The agent loop from chapter 2 is short: ask the model, run the tools it asks for, feed back the results, repeat until it answers in text. Nothing in that loop says how the model should organise a task that needs twenty tool calls. On short tasks it does not matter. On long ones it is the main thing that goes wrong, and this chapter is about the techniques that fix it.

All code is in `code/ch05/`. The models are scripted: each one is a Python function that reads the conversation and returns what a model would plausibly return, including the mistakes the chapter needs. Every number printed below comes from those scripts, so the numbers are illustrations of the mechanics and not measurements of a real model. A live model (set `AIBOOK_LIVE=1`) will make different mistakes, in different places, on different runs. The techniques are the same.

## Case: Kvartal's analyst agent

Kvartal sells search and question answering over company earnings calls and financial filings. Its analyst agent gets questions like this one from a customer:

> Compare gross margin trends for Nordvik Software, Halden Retail and Brightwell Devices over the last four quarters.

**Gross margin** is the share of revenue left after the direct cost of what was sold: (revenue − cost of revenue) / revenue. A software company might keep 72% and a retailer 30%. The customer wants to know whether each company's margin is rising or falling.

The agent has three tools, in `ch05/kvartal.py`:

- `find_company(name)` returns the ticker (the short code a company is listed under, such as `NDVK`) for a company name.
- `get_financials(ticker, quarter)` returns one company's revenue and cost of revenue for one quarter, in millions of US dollars.
- `calculate(expression)` evaluates plain arithmetic. Language models are unreliable at arithmetic on numbers with several digits, so the tool description says to use it for every calculation.

The companies and figures are invented for this book. The task needs three ticker lookups, twelve figure lookups (three companies times four quarters), twelve calculations and three trend labels. The system prompt fixes the definitions and asks for the answer as one JSON object:

```python
SYSTEM = """You are Kvartal's analyst agent. You answer questions about company financials using the tools.

- The latest calendar quarter is 2026-Q3.
- Gross margin is (revenue - cost of revenue) / revenue, as a percentage to one decimal place.
- A trend is "rising" if the last quarter's margin is more than 0.5 points above the first quarter's,
  "falling" if it is more than 0.5 points below, otherwise "flat".
- Every company in a comparison must cover the same quarters.
- Finish with one JSON object and nothing after it:
  {"quarters": [...], "margins": {"TICKER": {"2026-Q1": 12.3, ...}}, "trend": {"TICKER": "rising"}, "summary": "..."}"""
```

## Why long tasks fail without a plan

Give that task to the plain loop from chapter 2 with no further guidance:

```python
def run_naive(world: KvartalWorld) -> Run:
    model = get_model(ScriptedModel(naive_policy))
    return run_agent(model, world.tools(), TASK, system=SYSTEM, max_steps=40)
```

```text
$ python -m ch05.run_no_plan
task: Compare gross margin trends for Nordvik Software, Halden Retail and Brightwell Devices over the last four quarters.

  turn  1: I need the tickers first.
           find_company (Nordvik Software)
  turn  2: find_company (Halden Retail)
  turn  3: find_company (Brightwell Devices)
  turn  4: Now Nordvik's figures.
           get_financials (NDVK 2025-Q4)
  turn  5: get_financials (NDVK 2026-Q1)
  turn  6: get_financials (NDVK 2026-Q2)
  turn  7: get_financials (NDVK 2026-Q3)
  turn  8: Now Halden.
           get_financials (HLDN 2025-Q4)
  turn  9: Halden's remaining quarters.
           get_financials (HLDN 2026-Q2)
  turn 10: get_financials (HLDN 2026-Q3)
  turn 11: Now Brightwell.
           get_financials (BRWL 2025-Q4)
  turn 12: get_financials (BRWL 2026-Q1)
  turn 13: get_financials (BRWL 2026-Q2)
  turn 14: get_financials (BRWL 2026-Q3)
  turn 15: final answer

model calls: 15 | tool calls: 14 | tokens in/out: 10757/317

          2025-Q4  2026-Q1  2026-Q2  2026-Q3   trend
  NDVK       72.1     72.8     73.5     74.2   rising
  HLDN       31.2     30.8     30.4     29.9   falling
  BRWL       41.8     40.9     42.6     41.1   falling
  NDVK 72.1% to 74.2% (rising); HLDN 31.2% to 29.9% (falling); BRWL 41.8% to 41.1% (falling).

cells that match the filings: 10/12
true values: HLDN 2026-Q1 28.1, BRWL 2026-Q3 43.1
```

The report looks complete and reads well. Two of its twelve figures are wrong, and one of its three conclusions is the opposite of the truth.

Look at turn 9. After Halden's first quarter the agent went for "the remaining quarters" and fetched Q2 and Q3. It never fetched 2026-Q1. When it wrote the report it filled that cell with 30.8, a number that sits neatly between its neighbours. The real figure is 28.1: Halden had a bad quarter, and the report hides it. Then the agent never called the calculator. It worked out twelve margins itself and got one wrong: Brightwell's last quarter is 43.1, not 41.1, so Brightwell's margin is rising, and the report says falling.

These are three distinct failures, and each one becomes more likely as the task gets longer.

**Lost track of progress.** Nothing in the conversation says "9 of 12 lookups done, these three remain". The agent has to reconstruct that from a growing pile of tool results every turn. With twelve nearly identical calls, skipping one is easy.

**A gap filled with a guess.** A model asked for a complete table produces a complete table. A missing input does not stop it; it writes the most plausible value. Nothing in the output marks that cell as different from the others.

**A step skipped.** The instruction to use the calculator was in the tool description from the start. Fourteen turns later, with the data in hand and the answer in reach, the agent went straight to writing.

There is also the arithmetic of chapter 1: if each step succeeds 97% of the time, a 27-step task succeeds end to end 0.97^27 = 44% of the time. A plan does not change the exponent, but it gives you places to check the work before the end.

The cost is worth noting too. The agent made one tool call per turn, so 14 tool calls took 15 model calls, and every one of those calls re-sent the whole conversation so far.

## Decomposition

**Decomposition** means splitting a task into smaller steps that can each be done, and checked, on their own. For the Kvartal question a reasonable decomposition is:

1. Find the three tickers.
2. Fetch four quarters of figures for Nordvik.
3. The same for Halden.
4. The same for Brightwell.
5. Calculate twelve margins with the calculator.
6. Check that every figure has a lookup and a calculation behind it, then label the trends.

A decomposition written down does three things that the same reasoning left implicit does not. It makes the total visible: twelve lookups, so a count of eleven is detectably wrong. It shows which steps depend on each other: step 5 needs steps 2 to 4, but steps 2, 3 and 4 are independent, so they can be requested together. And it gives the work a shape that survives a long context: the agent can look at the list and see what is left.

Good steps are concrete (they name the companies and quarters), sized so that one step is a handful of tool calls, and each has a result you can state. "Research the companies" is not a step. "Fetch revenue and cost of revenue for Halden Retail, 2025-Q4 to 2026-Q3 (4 lookups)" is.

The model writes the decomposition, not you. If you could write the steps in advance for every question, you would not need an agent: you would write a workflow, the fixed-control-flow design from chapter 1. Planning is what the agent does when the steps depend on the question.

## Two ways to organise the work

There are two basic shapes, and most production agents are a mixture.

**ReAct** (reason and act) interleaves thinking and doing. On each turn the model writes a short thought about what to do next, makes a tool call, reads the result, and thinks again. This is what the plain agent loop does already; the run above is a ReAct run, with the thoughts printed next to the calls. Its strength is that every decision is made with the latest information, so it adapts immediately when a result is surprising. Its weakness is what you just saw: it decides one step at a time, with no view of the whole.

**Plan-and-execute** separates the two. One model call writes the whole plan. Then the steps are carried out, one by one, often by a cheaper model or a smaller loop that sees only its own step. A final call writes the answer. Its strengths are a visible plan you can inspect or show to a user before anything runs, small contexts for each step, and steps that can run in parallel. Its weakness is that the plan was written before any tool result was seen, so it will sometimes be wrong, and you need a mechanism for changing it.

The practical middle is a ReAct loop that is required to write its plan down and keep it up to date. That is the to-do list.

## A to-do list the agent keeps

An agent **to-do list** is a plan stored by your code and edited by the model through tools. The model writes the list first, marks items as it goes, and can rewrite the list when the plan changes. Coding agents use this pattern heavily, and it is simple to build:

```python
class TodoList:
    """The agent's plan, held by your code and edited through two tools."""

    def todo_write(self, items: list) -> str:
        if not items:
            raise ToolError("give at least one item")
        self.items = [{"text": str(t), "status": "pending", "note": ""} for t in items]
        self.rewrites += 1
        return self.render()

    def todo_update(self, item: int, status: Status, note: str = "") -> str:
        if not 1 <= item <= len(self.items):
            raise ToolError(f"no item {item}; the list has items 1 to {len(self.items)}")
        ...
        self.items[item - 1].update(status=status, note=note)
        return self.render()
```

Both tools return the whole list, rendered as text. That detail matters. In a long run the original task and the system prompt are thousands of tokens back, and models attend less reliably to instructions buried in the middle of a long context. Every `todo_update` puts the current plan, with its ticks, at the very end of the conversation, which is where the model reads most carefully.

Two sentences are added to the system prompt, and the list's tools are added to the tool set:

```python
PLAN_FIRST = """

Before any other work, write your plan with todo_write. Mark each step done with todo_update as you finish it.
Steps that do not depend on each other can be requested in the same turn."""

run = run_agent(model, [*world.tools(), *todos.tools()], TASK, system=SYSTEM + PLAN_FIRST, max_steps=40)
```

```text
$ python -m ch05.run_todo
  turn  1: todo_write
  turn  2: find_company x3 (Nordvik Software; Halden Retail; Brightwell Devices)
  turn  3: todo_update (1 done) + get_financials x4 (NDVK 2025-Q4; NDVK 2026-Q1; NDVK 2026-Q2; NDVK 2026-Q3)
  turn  4: todo_update (2 done) + get_financials x4 (HLDN 2025-Q4; HLDN 2026-Q1; HLDN 2026-Q2; HLDN 2026-Q3)
  turn  5: todo_update (3 done) + get_financials x4 (BRWL 2025-Q4; BRWL 2026-Q1; BRWL 2026-Q2; BRWL 2026-Q3)
  turn  6: todo_update (4 done) + calculate x12
  turn  7: todo_update x2 (5 done; 6 done 12 lookups, 12 calculations)
  turn  8: final answer

model calls: 8 | tool calls: 34 | tokens in/out: 12758/681

to-do list at the end:
[x] 1. Find the tickers for Nordvik Software, Halden Retail and Brightwell Devices
[x] 2. Fetch revenue and cost of revenue for Nordvik Software, 2025-Q4 to 2026-Q3 (4 lookups)
[x] 3. Fetch revenue and cost of revenue for Halden Retail, 2025-Q4 to 2026-Q3 (4 lookups)
[x] 4. Fetch revenue and cost of revenue for Brightwell Devices, 2025-Q4 to 2026-Q3 (4 lookups)
[x] 5. Calculate gross margin for all 12 company-quarters with the calculator
[x] 6. Check that all 12 figures have a lookup and a calculation, then label each trend  (12 lookups, 12 calculations)

          2025-Q4  2026-Q1  2026-Q2  2026-Q3   trend
  NDVK       72.1     72.8     73.5     74.2   rising
  HLDN       31.2     28.1     30.4     29.9   falling
  BRWL       41.8     40.9     42.6     43.1   rising
  NDVK 72.1% to 74.2% (rising); HLDN 31.2% to 29.9% (falling); BRWL 41.8% to 43.1% (rising).

cells that match the filings: 12/12 | verifier problems: 0 | open to-dos: 0
```

Twelve of twelve. The agent made 34 tool calls instead of 14, because it now uses the calculator and maintains its list, yet it needed 8 model calls instead of 15. The plan grouped the lookups by company, and four independent lookups can be requested in one turn (the parallel tool calls of chapter 2). Planning and parallelism go together: you can only batch steps you have identified as independent.

A to-do list also gives your code something to check. `todos.open_items()` is a plain Python list. If the agent gives a final answer while items are open, your code can refuse the answer and send the agent back, without asking a model anything. Exercise 1 builds that gate.

A to-do list is a strong nudge and nothing more. The scripted model here follows its list faithfully. A live model usually does, but it can also tick an item it has not finished, or stop updating the list halfway through. Treat the list as the agent's working aid and do the real checking separately, as the verification section shows.

## Plan-and-execute, and re-planning when a step fails

Now the explicit version, in `ch05/plan_execute.py`. Three model roles, each with its own prompt:

```python
PLANNER = """Break the task into the shortest list of steps that will complete it. Each step must be something
one worker can do with these tools: find_company, get_financials, calculate. Name companies and quarters
explicitly in every step. Do not include writing the final report.

Task: {task}
{progress}
Reply with JSON only: {{"steps": ["..."], "note": "anything the report writer must know"}}"""

EXECUTOR = """Carry out the one step you are given, using the tools. Use only values from the notes or from tool
results. When the step is complete reply "Done." If it cannot be completed, reply "FAILED: " and the reason."""
```

The executor is the ordinary agent loop, run once per step. It does not see the whole task or the earlier steps' conversations. It sees its step and a set of notes that your code builds from the tool results so far:

```python
for n, step in enumerate(plan["steps"], 1):
    brief = f"Step: {step}\n\nKnown so far:\n{json.dumps(notes_from(out.log))}"
    run = run_agent(executor, world.tools(), brief, system=EXECUTOR, max_steps=15)
    out.log += run.messages
    if run.final.startswith("FAILED") or run.stop_reason != "final":
        failure = f"Step {n} ({step}) {run.final or 'ran out of steps'}"
        break
    done.append(step)
```

Plans meet reality. To show it, run the task in a world where Brightwell has not yet filed its latest quarter: `KvartalWorld(unfiled={("BRWL", "2026-Q3")})`. The plan asks for a figure that does not exist.

There are three possible reactions to a failed step. Stopping gives the customer nothing. Pressing on with the remaining steps gives a table with a hole in it, or, worse, a hole filled with a guess. **Re-planning** means going back to the planner with the task, the steps already completed and the failure, and asking for a new plan for the remaining work:

```python
progress = "\nCompleted steps:\n" + "\n".join(f"- {s}" for s in done) + f"\n{failure}\nPlan only the remaining work.\n"
plan = make_plan(planner, task, progress)
```

```text
$ python -m ch05.plan_execute
plan 1:
  1. Find the tickers for Nordvik Software, Halden Retail and Brightwell Devices.
  2. Fetch revenue and cost of revenue for Nordvik Software for 2025-Q4, 2026-Q1, 2026-Q2, 2026-Q3.
  3. Fetch revenue and cost of revenue for Halden Retail for 2025-Q4, 2026-Q1, 2026-Q2, 2026-Q3.
  4. Fetch revenue and cost of revenue for Brightwell Devices for 2025-Q4, 2026-Q1, 2026-Q2, 2026-Q3.
  5. Calculate gross margin for all three companies for 2025-Q4, 2026-Q1, 2026-Q2, 2026-Q3.
  step 1: 3 tool calls -> Done.
  step 2: 4 tool calls -> Done.
  step 3: 4 tool calls -> Done.
  step 4: 4 tool calls -> FAILED: BRWL has not filed 2026-Q3 yet; its latest filed quarter is 2026-Q2
  -> re-planning
plan 2:
  1. Fetch revenue and cost of revenue for 2025-Q3 for Nordvik Software, Halden Retail and Brightwell Devices.
  2. Calculate gross margin for all three companies for 2025-Q3, 2025-Q4, 2026-Q1, 2026-Q2.
  step 1: 3 tool calls -> Done.
  step 2: 12 tool calls -> Done.

model calls: 15 | tool calls: 30 | tokens in/out: 6762/764

          2025-Q3  2025-Q4  2026-Q1  2026-Q2   trend
  NDVK       71.4     72.1     72.8     73.5   rising
  HLDN       31.5     31.2     28.1     30.4   falling
  BRWL       42.0     41.8     40.9     42.6   rising
  NDVK 71.4% to 73.5%; HLDN 31.5% to 30.4%; BRWL 42.0% to 42.6%. Brightwell Devices has not filed 2026-Q3, so all three companies are compared over 2025-Q3 to 2026-Q2.

cells that match the filings: 12/12 | verifier problems: 0
```

The second plan is the interesting part. The system prompt says every company must cover the same quarters, so the planner moved the whole comparison back one quarter, kept the nine lookups that were still useful, asked for three new ones, and left a note that the writer put in the summary. A fixed retry would never have produced this: the lookup was not going to succeed however many times it was tried.

Four design points carry over to any implementation:

- **The failure message must say what happened and what is possible.** The tool's error included "its latest filed quarter is 2026-Q2". Without that, the planner would have had nothing to plan with. This is the recoverable-error rule from chapter 3, and it matters most here.
- **Retry first, re-plan second.** A timeout is worth one retry of the same step. Re-planning is for failures that a retry cannot fix: missing data, a wrong assumption, a tool that cannot do what the plan assumed.
- **Limit the number of re-plans.** `max_replans=2` in the code. A planner that keeps producing plans that fail is a loop with a larger body, and it needs a stop condition like any other.
- **Keep the completed work.** The planner is told what is done and asked to plan only the rest. Starting from scratch repeats lookups and, for tools with side effects, repeats actions.

The to-do agent handles the same situation inside its single loop by calling `todo_write` again with a new list. Exercise 3 does that. The difference is only where the decision is made: in the same model call that sees the error, or in a separate planning call.

Note the token figures. Plan-and-execute made 15 model calls but used 6,762 input tokens, about half of the to-do agent's 12,758. Each executor call sees only its step and the notes, not the whole history. Chapter 11 develops this idea: a step executor is a small sub-agent with its own context.

## Reflection and its limits

**Reflection** means asking the model to review its own output and correct it. It is cheap to add: one more message. Take the wrong report from the first run and continue the same conversation:

```python
REFLECT = "Review your report. Check every figure and every trend label, fix any errors, and give the full report again."
reflected = run_agent(model, world.tools(), REFLECT, system=SYSTEM, messages=first.messages)
```

```text
$ python -m ch05.run_verify
1. no plan: 10/12 cells match the filings, 2 verifier problem(s)
    - HLDN 2026-Q1: no get_financials lookup in this run backs the figure 30.8
    - BRWL 2026-Q3: the report says 41.1, the looked-up figures give 43.1

   reflection says: I rechecked each figure against the numbers I looked up. BRWL 2026-Q3 was wrong: (704.3 - 400.7) / 704.3 is 43.1%, not 41.1%, so Brightwell's trend is rising. The other figures stand.
2. after one reflection call: 11/12 cells match the filings, 1 verifier problem(s)
    - HLDN 2026-Q1: no get_financials lookup in this run backs the figure 30.8
```

Reflection found the arithmetic error and missed the invented figure. The script is written that way on purpose, because it shows the pattern you should expect. A reviewer can catch an error when the evidence against it is in front of it: the revenue and cost were in the conversation, and redoing the division exposes the mistake. The invented figure is different. The reviewer is the same model, reading the same context, with the same belief that the table is complete. A cell with no lookup behind it does not look wrong. Finding it requires noticing an absence among fourteen tool results, and that is the kind of bookkeeping the model already failed at once.

Stated generally: a model reviewing its own work shares its own blind spots. Reflection helps with slips. It does little for errors of assumption, for missing work the model believes it did, or for anything where a fluent wrong answer looks the same as a right one. A live model may well catch this particular gap on a given run; you cannot rely on it, and it will report "all figures verified" either way.

Two things improve reflection. Give the review to a separate call with fresh context and a specific checklist ("for each cell, name the tool result it came from") instead of "check your work". And, where you can, replace it with a check that is not a model at all.

## Verification with something external

**Verification** means checking the agent's output against something outside the model: a test suite, a database query, a schema, a recomputation. The check is code, so it does not get tired on turn 14 and does not find a fluent answer persuasive.

For Kvartal's report, a verifier can check three things without knowing the right answer. It reads the report and the run's own trajectory (the recorded messages, from chapter 2):

```python
def verify(text: str, messages: Sequence[Message], companies: int = 3, quarters: int = 4) -> list[str]:
    """Check a report against the run that produced it. Returns the problems found."""
    ...
    looked_up = lookups_in(messages)   # (ticker, quarter) -> (revenue, cost), from this run's tool results
    for ticker, row in margins.items():
        for q in qs:
            if q not in row:
                problems.append(f"{ticker} {q}: missing from the report")
            elif (ticker, q) not in looked_up:
                problems.append(f"{ticker} {q}: no get_financials lookup in this run backs the figure {row[q]}")
            elif abs(row[q] - gross_margin(*looked_up[(ticker, q)])) > 0.05:
                problems.append(f"{ticker} {q}: the report says {row[q]}, the looked-up figures give {gross_margin(*looked_up[(ticker, q)])}")
```

Shape: three companies, four consecutive quarters, every cell present. Grounding: every figure in the report traces to a lookup the agent actually made in this run. Arithmetic: the margin recomputed from that lookup matches the report, and the trend label follows from the margins. The second check is the one that catches invented numbers, and it is only possible because the loop records every tool call.

The verifier's output goes back to the agent as the next message, and the loop continues from where it stopped:

```python
def run_verified(model, tools, task, system, check, max_rounds=2, ...):
    runs = [run_agent(model, tools, task, system=system, max_steps=max_steps, messages=messages)]
    for _ in range(max_rounds):
        problems = check(runs[-1].final, runs[-1].messages)
        if not problems or runs[-1].stop_reason != "final":
            return runs, problems
        feedback = "Your report failed these checks:\n" + "\n".join(f"- {p}" for p in problems) + "\nFix them and give the full report again."
        runs.append(run_agent(model, tools, feedback, system=system, max_steps=max_steps, messages=runs[-1].messages))
    return runs, check(runs[-1].final, runs[-1].messages)
```

```text
   repair round: ['get_financials', 'calculate', 'calculate']
3. after the verifier's feedback: 12/12 cells match the filings, 0 verifier problem(s)

          2025-Q4  2026-Q1  2026-Q2  2026-Q3   trend
  NDVK       72.1     72.8     73.5     74.2   rising
  HLDN       31.2     28.1     30.4     29.9   falling
  BRWL       41.8     40.9     42.6     43.1   rising
```

Told exactly which two cells failed and why, the agent made the missing lookup, used the calculator for both cells and resubmitted. The feedback was specific, so the repair was three tool calls.

What plays the role of the verifier depends on the product. For a coding agent it is the test suite and the type checker. For an agent that writes SQL it is running the query and checking the result's shape. For extraction it is a schema. For an agent that changes records it is reading the record back. When you design an agent, ask early what the external check will be; a task with no possible check is a task where you will not know the error rate. The checks here are also the beginning of an evaluation suite, which Book 5 covers in depth.

A verifier has limits too. This one would accept a report built on the wrong company (Nordvik Energy instead of Nordvik Software) as long as the lookups and arithmetic were consistent. Verification proves the properties you thought to check.

## Completion criteria

The plain loop stops when the model answers in text. That makes "done" the model's opinion. **Completion criteria** are the conditions, written down before the run, under which the task counts as finished. Good ones are checkable by code. For the Kvartal task:

- The report parses and has three companies and four consecutive quarters.
- All twelve figures are backed by a lookup in this run and match a recomputation.
- Every trend label follows from the figures.
- No to-do item is open.

And the other side, the conditions under which the agent must stop without finishing: the step limit (40 tool calls here), two repair rounds, two re-plans. When a limit is hit, the right output is a report of what was completed and what was not. `run_verified` returns the open problems for that reason; the caller decides whether to show a partial answer, escalate or fail.

State the criteria in the prompt as well as in code. An agent that knows it will be checked for "every figure backed by a lookup" plans for it, as item 6 of the to-do list did. But the code is what enforces them. Agents stop early for ordinary reasons: the answer looks finished, the context is long, a step returned something that reads like a conclusion. They also run on past the finish, polishing or re-checking, when nothing tells them they have arrived. Both are fixed by the same thing: a definition of done that the loop can evaluate.

## Reasoning effort as a planning aid

Everything so far makes planning visible: a list, a plan object, notes. Models can also plan privately. Current models can produce a block of reasoning before their answer, in which they work through the problem; providers call this thinking, extended thinking or reasoning. **Reasoning effort** is the setting that controls how much of it the model does.

In Anthropic's Messages API the setting is `output_config.effort`, with levels from `low` to `max`; the documentation notes that it affects all output tokens, including tool calls, and that at lower levels the model makes fewer tool calls and at higher levels it is more likely to explain a plan before acting (platform.claude.com/docs/en/build-with-claude/effort, checked 2 December 2026). OpenAI's Responses API has `reasoning.effort`, and bills reasoning tokens as output tokens (developers.openai.com/api/docs/guides/reasoning, checked 2 December 2026). The level names and defaults differ by model, so read the current page for the model you use. The scripted models in this book do not reason, so nothing here was run with these settings.

For multi-step work, more reasoning before the first tool call tends to produce a better first plan: the model can notice that twelve lookups are needed, or that the quarters must match across companies, before it starts. It is a complement to the techniques above and does not replace them. Private reasoning is not stored by your code, cannot be checked by your code, and does not stop the model losing track on turn 14. It also costs output tokens and latency on every turn where it is used. The practical approach is to treat effort as a dial you set per task type by measuring: run your evaluation set at two levels and compare success rate, cost and latency. Chapter 14 returns to this.

## What planning costs

Every technique in this chapter adds model calls, tokens or both. Here is the whole set on the same task (plan-and-execute is run here in the normal world, without the unfiled quarter, so the rows are comparable):

```text
$ python -m ch05.compare_cost
approach                     model   tool   tokens  tokens     cells
                             calls  calls       in     out     right
no plan                         15     14    10757     317     10/12
no plan + reflection            16     14    11957     482     11/12
no plan + verifier              18     17    14599     477     12/12
to-do list + verifier            8     34    12758     681     12/12
plan-and-execute                12     27     5435     600     12/12
```

Token counts are the scripted model's rough estimate (four characters per token), so read them as proportions.

The rows show a few things. Reflection cost one model call and 1,200 input tokens, because the review call re-reads the entire conversation, and fixed half the problem. The verifier cost nothing to run (it is code) and three more model calls for the repair. The to-do list doubled the output tokens, since the plan and its updates are text the model writes, and providers generally charge more for an output token than for an input token (check your provider's price list). Exercise 4 measures that overhead directly: in this run, to-do calls are 29% of output tokens.

Against that, the to-do agent used about half the model calls of the unplanned one. Model calls are where latency comes from. If a call takes three seconds, 15 sequential calls are 45 seconds and 8 are 24.

So planning is not free, and it does not pay on short tasks. For a two-step task, a to-do list is pure overhead: an extra turn to write a plan for work the model would have done correctly anyway. A reasonable rule: no explicit planning below about five tool calls; a to-do list when the task is long, has parallel parts or must cover a known set of items; separate plan-and-execute when you want the plan inspected before it runs, or when per-step contexts need to stay small. External verification is worth having at any length whenever a check exists, because it is the only row in the table whose cost is mostly code.

## Tool walkthrough: Pydantic AI

Pydantic AI is an agent framework from the team behind Pydantic. It is one option among several; LangGraph (chapter 6's walkthrough) and the OpenAI Agents SDK (chapter 11) cover similar ground, and chapter 9 compares them. It is used here because one of its features maps directly onto this chapter: an **output validator**, a function that checks the agent's final answer and can send the model back to fix it.

The API below was checked against the documentation on 1 December 2026: the output page (pydantic.dev/docs/ai/core-concepts/output/), the tools page (pydantic.dev/docs/ai/tools-toolsets/tools/) and the testing page (pydantic.dev/docs/ai/guides/testing/). The code was run for this book with `pydantic-ai-slim` 2.80.0, offline, using the library's `FunctionModel`, which lets a Python function stand in for the model in the same way this book's `ScriptedModel` does. Install it with `pip install -r ch05/requirements.txt`.

The agent declares its output as a Pydantic model, and its dependencies (here the Kvartal world) as a type:

```python
class MarginReport(BaseModel):
    quarters: list[str]
    margins: dict[str, dict[str, float]]
    trend: dict[str, Literal["rising", "falling", "flat"]]
    summary: str


agent = Agent(output_type=MarginReport, deps_type=KvartalWorld, instructions=SYSTEM, retries={"output": 2})


@agent.tool
def get_financials(ctx: RunContext[KvartalWorld], ticker: str, quarter: str) -> dict:
    """Get revenue, cost of revenue and operating income for one company and quarter, in USD millions."""
    return ctx.deps.get_financials(ticker, quarter)
```

`output_type` replaces the "finish with one JSON object" instruction and `parse_report`: the framework gives the model a tool for submitting the answer and validates the arguments against `MarginReport`, so a report with `"trend": "up"` is rejected before your code sees it. `@agent.tool` replaces this book's `@tool` decorator; the schema comes from the type hints and the description from the docstring. `ctx.deps` is how a tool reaches the world without global variables.

The validator is this chapter's grounding check:

```python
@agent.output_validator
def grounded(ctx: RunContext[KvartalWorld], report: MarginReport) -> MarginReport:
    """Reject a report with a figure that no lookup in this run backs, or that the lookups contradict."""
    problems = []
    for ticker, row in report.margins.items():
        for quarter, value in row.items():
            if (ticker, quarter) not in ctx.deps.lookups:
                problems.append(f"{ticker} {quarter}: no get_financials lookup backs the figure {value}")
            elif abs(value - gross_margin(*FIGURES[(ticker, quarter)][:2])) > 0.05:
                problems.append(...)
    if problems:
        raise ModelRetry("The report failed these checks: " + "; ".join(problems) + ". Fix them and submit again.")
    return report
```

Raising `ModelRetry` is the framework's version of `run_verified`: the message goes back to the model and the run continues. `retries={"output": 2}` is the limit on repair rounds; the documentation gives the default as 1. The scripted function skips one lookup and invents the figure, as before:

```text
$ python -m ch05.pydantic_ai_walkthrough
model -> get_financials x11
model -> final_result x1
retry -> The report failed these checks: HLDN 2026-Q1: no get_financials lookup backs the figure 30.8. Fix them and submit again.
model -> get_financials x1 HLDN 2026-Q1
model -> final_result x1

NDVK  [72.1, 72.8, 73.5, 74.2]  rising
HLDN  [31.2, 28.1, 30.4, 29.9]  falling
BRWL  [41.8, 40.9, 42.6, 43.1]  rising
lookups made: 12 | model requests: 4
```

Compared with the plain-Python version, the framework replaced the loop, the JSON parsing, the schema check and the repair loop. It did not replace the check itself: deciding what "grounded" means for your task is still your code. One detail from running it: in this version the validator's message reaches the model as a tool result on the output tool, marked with `outcome='retried'`. Version 2 changed that shape from earlier releases, which is a small example of why this book's rule is to run tool code and not write it from memory.

If the limit is reached, the run raises an exception. Catch it and return a partial result or escalate; do not let it become a 500 error in front of a customer.

## Common mistakes

- **Planning everything.** A to-do list on a two-step task adds a turn and output tokens for nothing. Decide by task length.
- **A plan nobody checks.** The model writes a fine plan, then drifts from it. If the plan is not held by your code, you cannot tell.
- **Trusting the ticks.** A model can mark an item done that it did not do. Completion comes from verifying the result, not from the list's state.
- **Vague steps.** "Gather the data" cannot be checked or counted. Steps should name what will be fetched and how many calls that is.
- **Re-planning from scratch.** Throwing away completed work repeats lookups and, with write tools, repeats side effects.
- **No limit on repair rounds or re-plans.** Feedback loops need the same stop conditions as the main loop.
- **Treating reflection as verification.** "The model checked its work" is not evidence. If code can check it, use code.
- **Verifying against the model's own account.** Check the report against the tool results in the trajectory, never against the model's statement that it looked something up.
- **Error messages with no way forward.** A failed step that says only "not found" gives the planner nothing to re-plan with.
- **Letting the model do arithmetic.** Give it a calculator tool, and have the verifier recompute anyway.

## Summary

Long tasks fail in the plain agent loop because nothing tracks progress: the agent loses its place, fills gaps with plausible values and skips steps it was told to do. Decomposition makes the work countable. ReAct decides one step at a time with fresh information; plan-and-execute writes the whole plan first and runs steps in small contexts; a to-do list held by your code gives a single loop most of the benefit of both and keeps the plan at the end of the context. When a step fails in a way a retry cannot fix, re-plan the remaining work with the failure and the completed steps in hand, a limited number of times. Reflection catches slips but shares the model's blind spots. Verification by code, against the run's recorded tool results, catches what reflection cannot, and its findings go back to the agent as specific feedback. Completion criteria turn "done" from the model's opinion into something the loop evaluates. All of this costs calls and tokens, so measure it, and skip explicit planning on short tasks.

## Terms introduced

- **decomposition**: splitting a task into smaller steps that can each be carried out and checked on their own.
- **plan-and-execute**: a design in which one model call writes the whole plan, the steps are then carried out one by one, and a final call writes the answer.
- **ReAct**: a design in which the model alternates a short written thought with a tool call, deciding each step after seeing the previous result.
- **to-do list (agent)**: a plan stored by your code that the model writes and updates through tools while it works.
- **re-planning**: asking for a new plan for the remaining work after a step fails or a result contradicts the plan, keeping what is already done.
- **reflection**: asking a model to review and correct its own output.
- **verification**: checking an agent's output against something outside the model, such as tests, a query, a schema or a recomputation.
- **completion criteria**: conditions stated before the run, ideally checkable by code, under which the task counts as finished.
- **reasoning effort**: a provider setting that controls how much the model reasons before it answers, trading tokens and latency for quality.

## Interview questions

**1. Your agent works on three-step tasks and fails on twenty-step ones. Where do you look first?**

At the trajectories of failed runs, looking for three patterns: steps that were never done, values in the answer with no tool result behind them, and instructions from the start of the prompt that were ignored late in the run. Those point to missing progress tracking. I would add a plan the agent maintains through a tool, batch independent steps into one turn to shorten the run, and add a code check on the final answer. I would also compute the expected end-to-end success from the per-step success rate, to see whether the failure rate is simply compounding error.

**2. Compare ReAct with plan-and-execute. When would you choose each?**

ReAct decides each step after seeing the last result, so it adapts well and suits exploratory tasks where the next step depends on what was found. It has no view of the whole, so it loses track on long tasks. Plan-and-execute writes the plan up front, which gives a plan you can show or approve, small per-step contexts, and parallel steps; its plan can be wrong, so it needs re-planning. I would use ReAct with a to-do list as the default, and separate plan-and-execute when the plan needs review before running or the steps are large enough to deserve their own context.

**3. Why does a to-do list help when the model wrote the plan itself and could simply remember it?**

Three reasons. Each update returns the list, so the current plan sits at the end of the context, where the model attends to it, instead of thousands of tokens back. The list makes the total explicit, so a missing item is visible. And the list lives in my code, so I can check it: refuse a final answer while items are open, show progress to a user, or log it.

**4. A step in the plan fails. What should the system do?**

Classify the failure. Transient errors such as timeouts get a bounded retry of the same step. Failures a retry cannot fix, such as missing data or a wrong assumption, go back to the planner with the completed steps and the error, asking for a plan for the remaining work only. The number of re-plans is limited. When limits are hit, return what was completed and what was not. All of this depends on tool errors that say what is possible, not only what went wrong.

**5. Is asking the model to double-check its answer enough? Why not?**

It catches slips where the evidence is in the context, such as arithmetic. It does poorly on errors of assumption and on missing work, because the reviewer is the same model reading the same context with the same beliefs, and a fluent wrong answer does not look wrong. I would use reflection only where no external check exists, give it a fresh context and a specific checklist, and prefer verification by code: tests, recomputation, a schema, or tracing each claim to a tool result.

**6. How do you verify an answer when you do not know the right answer?**

Check properties that do not need it. Shape: the output matches a schema and covers everything requested. Grounding: every figure or claim traces to a tool result recorded in this run. Consistency: derived values recompute correctly from the recorded inputs. For actions, read the state back. None of these proves the answer is right, but together they remove invented values and arithmetic errors, which are common failure classes.

**7. How does your agent know it is finished?**

By completion criteria defined before the run and evaluated by code: the required output exists and validates, the checks pass, no plan items are open. Plus negative conditions that force a stop: step limit, token budget, repair rounds. The model's own "I'm done" is one input, not the decision. The criteria are also stated in the prompt so that the agent plans towards them.

**8. What does planning cost, and when is it not worth it?**

A planning turn, output tokens for the plan and its updates, and input tokens because that text is re-sent on later turns. A separate planner adds calls. In return you usually get fewer model calls through batching and fewer failed runs. On tasks of a few tool calls the overhead buys nothing, so I would turn explicit planning on by task type and confirm with measurements of success rate, calls and tokens per task.

## Exercises

Solutions are in `code/ch05/solutions/`.

1. **A gate on the to-do list.** Write `run_gated`, which runs the agent and, if it gives a final answer while `todos.open_items()` is not empty, sends it back with the list of open items. Test it with a scripted agent that answers straight after the lookups. Solution: `ex1_todo_gate.py`.

2. **A stricter verifier.** Extend `verify` so that every margin in the report must have a matching `calculate` call in the run. Run it on the no-plan agent and the to-do agent and compare. Solution: `ex2_calculator_check.py`.

3. **Re-planning inside one loop.** Run the to-do agent in `KvartalWorld(unfiled={("BRWL", "2026-Q3")})`. Script a model that follows its first list until the lookup fails, then calls `todo_write` with a new list that shifts the window back one quarter. Solution: `ex3_todo_replan.py`.

4. **The overhead of a plan.** For the to-do agent's run, compute what share of output tokens went on `todo_write` and `todo_update` calls, and what share of input tokens went on re-reading those calls and their results on later turns. Solution: `ex4_planning_overhead.py`.
