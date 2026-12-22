# Chapter 11: Multi-agent design

**What you will learn**

- What a sub-agent is in code: another run of the same loop, with its own messages, tools and instructions.
- The four reasons that justify splitting work across agents, and the reasons that do not.
- The common patterns: an orchestrator with sub-agents, agents as tools, handoffs, pipelines and a reviewer.
- What crosses the boundary between two agents, what is lost there, and how to write a brief that survives it.
- How to measure what a multi-agent design costs in tokens and time against a single agent doing the same task.
- The failure modes (vague briefs, duplicated work, runaway spawning) and when one agent is the better design.

"Multi-agent" sounds like an architecture. In code it is a small thing: an agent loop whose tool, when called, runs another agent loop. Everything interesting follows from one property of that arrangement. The second loop has its own context window (the text the model is sent on each call, chapter 1), so it knows nothing the first one knows unless the first one writes it down. That property is the whole benefit and the whole cost, and this chapter measures both.

The code is in `code/ch11/`. The models are scripted: each "model" is a function that reads the conversation and returns the next tool call or answer, and it pulls figures out of tool results with regular expressions where a real model would read. A live model would word things differently and would not be so tidy. What is real in both cases is which text each agent is sent and how many tokens that is, and those are what the chapter measures. Token counts use the book's rough estimate of four characters per token and are illustrations.

## What a sub-agent is

A **sub-agent** is an agent run started by another agent to do part of its task. It has:

- its own message list, starting empty except for the task it is given;
- its own system prompt (the standing instructions sent with every call);
- its own tools, which can be fewer than or different from the caller's;
- possibly its own model.

The agent that starts it is usually called the **orchestrator**. Chapter 1 described orchestrator–workers as a workflow pattern, where your code splits the task. Here the orchestrator is itself an agent: a model decides what to delegate and writes the instructions.

With `agentkit` from chapter 2, a sub-agent is a tool whose body calls `run_agent`:

```python
def research_company(company: str, brief: str) -> str:
    """Send one analyst to read one company's filings. They know nothing except the brief you write."""
    ...
    # A new message list, a new system prompt, a smaller tool set. Nothing is shared with the caller.
    run = run_agent(model, filing_tools(), brief, system=READER_SYSTEM, max_steps=8)
    ...
    return run.final  # only this crosses back
```

Two strings cross the boundary. Going in: the **brief**, the task description the orchestrator writes, which becomes the sub-agent's first user message. Coming out: the sub-agent's final text, which becomes a tool result in the orchestrator's context. The sub-agent's tool calls, the documents it read and its reasoning stay behind and are discarded when it returns. This is **context isolation**: each agent's working material stays out of the other's context window.

## Reasons to split, and reasons not to

There are four good reasons to use more than one agent.

**Context isolation.** A sub-task that needs a lot of reading to produce a small answer is the ideal case. Twenty tool results go into the sub-agent's context and four lines come back. The orchestrator's context stays small, which keeps it cheap per call and keeps its instructions from being buried (chapter 7 called the degradation of long contexts context rot).

**Parallelism.** Sub-tasks that do not depend on each other can run at the same time. Four sub-agents that each need a minute finish in about a minute.

**Different tools or permissions.** An agent that reads untrusted web pages should not also hold the tool that sends email. Splitting lets you give each agent the minimum it needs, and gives you a boundary at which to check what passes (chapter 15).

**Different models.** A small, fast model can do bulk reading while a stronger one plans and writes. This only helps if the sub-task really is easy enough for the smaller model, which you establish by testing.

And the reasons that do not hold up:

- **It mirrors an org chart.** A "researcher", a "writer" and an "editor" feel organised. But people are split into roles because one person cannot hold everything; a model's limit is its context, and three agents that all need the same context have gained nothing and now must pass it between them.
- **Each agent gets a persona.** A system prompt saying "you are a senior financial analyst" is a prompt change. It does not need a separate agent.
- **The single agent is unreliable, so add more.** If one agent with all the information gets it wrong, several agents with partial information and lossy messages between them will not get it right. Fix the tools, the prompt or the context first.

A useful test before splitting: can you write down the sub-task in a paragraph, such that someone with no other knowledge of the conversation could do it and report back in a paragraph? If yes, it is a candidate. If the sub-task needs "everything we have discussed so far", it is not.

## Patterns

**Orchestrator with sub-agents.** One agent plans, delegates and writes the answer. Sub-agents do bounded pieces and return summaries. This is the pattern in the case below and the most common in research and coding assistants.

**Agent as a tool.** The mechanism behind that pattern: a sub-agent wrapped so that the caller sees an ordinary tool with a name, a description and arguments. An **agent as a tool** returns control to the caller. The caller stays in charge and owns the final answer.

**Handoff.** A **handoff** transfers the conversation itself to another agent, which takes over and answers the user. Nothing returns to the first agent. Use it for routing: a front desk that decides whether a message is about billing or research and passes it on. The difference from an agent-as-tool is who speaks last and what the receiver sees. By default a handoff carries the whole conversation; a sub-agent sees only a brief.

`ch11/handoff.py` implements it in plain Python. A transfer is a tool call that changes which agent's instructions and tools the loop uses, while the message list carries on:

```python
            if tc.name.startswith("transfer_to_") and target in current.handoffs:
                messages.append(tool_result(tc, f"conversation transferred to {target}"))
                current = agents[target]  # new instructions and tools; the same messages
```

```text
$ python -m ch11.handoff
model call by front_desk  input tokens 127
model call by billing     input tokens 103
model call by billing     input tokens 141
answered by: billing
You're right: invoice INV-2291 shows two charges of SEK 4,900 on 1 November, and the second is a duplicate.
```

**Pipeline.** Agents in a fixed order, each consuming the previous one's output: extract, then analyse, then draft. The order is in your code, so this is a workflow (chapter 1) whose steps happen to be agents. It is the easiest multi-agent shape to test, because each stage has a defined input and output.

**Reviewer.** A second agent checks the first one's output. Chapter 5 noted that a model reviewing its own work shares its blind spots. A reviewer with a fresh context, different instructions and access to the sources does better, because it is not anchored on the reasoning that produced the draft. It is strongest when it checks against something external. Exercise 2 builds one that re-reads the filings behind each figure in a report.

These combine. A front desk hands off to a research agent, which fans out sub-agents and passes its draft to a reviewer.

## Case: Kvartal's research agent fans out, one sub-agent per company

Kvartal answers questions over company filings. An analyst asks:

> How did gross margin move from Q1 to Q3 2026 at Nordholm Industrier, Fjellvik Software, Arvika Retail and Saltö Energi, and what reason did each management give? Rank the four from most improved to most deteriorated.

`ch11/kvartal.py` holds four invented companies with three interim reports each. A report is a page of filing-style prose of about 325 tokens: the figures an analyst wants, a CEO comment, an outlook paragraph and accounting boilerplate. Two tools reach them, `list_filings(company)` and `read_filing(filing_id)`. Answering the question takes all twelve reports.

### Version 1: one agent

The single analyst has both tools. The scripted version does what a capable model does with independent lookups: it lists all four companies' filings in one turn, reads all twelve reports in the next turn using parallel tool calls (several tool calls in one model reply, chapter 2), then writes the report.

### Version 2: an orchestrator and four sub-agents

The orchestrator has one tool, `research_company`, shown above. It does not have the filing tools, so it cannot be tempted to read filings itself. Its scripted policy calls the tool four times in one turn, once per company. Sending the same kind of task to several sub-agents at once is called **fan-out**. Each sub-agent lists its company's filings, reads the three reports, and returns four lines. The orchestrator then merges the four summaries into the ranking.

`agentkit.run_agent` runs a turn's tool calls one after another. For sub-agents that wastes the parallelism, so `ch11/fanout.py` is a copy of the loop with one change:

```python
            # map() returns results in the order of the calls, whichever finishes first.
            outcomes = list(pool.map(lambda tc: execute(by_name, tc), allowed))
```

The results go back into the message list in the order the calls were made, not the order they finished. Otherwise the transcript changes from run to run, and so does anything cached on it.

Merging here is easy because the pieces do not overlap: one company each, same format. Merging is hard when sub-agents can contradict each other or cover the same ground. Make that less likely in the briefs (say what is in scope for each), and tell the orchestrator what to do when results conflict: report both with their sources rather than pick one silently.

### The measurement

`ch11/meter.py` wraps a model and records the input tokens of every call. `ch11/compare.py` runs both versions:

```text
$ python -m ch11.compare
ONE AGENT
  agent                        model calls  input tokens  output tokens  largest prompt
  single analyst                         3          5197            341            4441
Gross margin, Q1 to Q3 2026, most improved first:
1. Nordholm Industrier: 34.1% -> 36.4% (+2.3 points). Management: the price increases now cover the full order book and steel costs fell 8% from the first quarter.
2. Arvika Retail: 24.6% -> 24.5% (-0.1 points). Management: supplier price rises on dairy and coffee were passed on with a delay of about six weeks.
3. Fjellvik Software: 78.3% -> 74.2% (-4.1 points). Management: the parallel cloud environments ran for the whole quarter and the new AI bookkeeping assistant added inference costs of SEK 14 m.
4. Saltö Energi: 41.2% -> 29.5% (-11.7 points). Management: a wet, windy summer pushed spot prices down to EUR 29 per MWh and only 35% of output was hedged.

ORCHESTRATOR + 4 SUB-AGENTS
  agent                        model calls  input tokens  output tokens  largest prompt
  orchestrator                           2          1296            718            1066
  reader: Nordholm Industrier            3          2069            114            1364
  reader: Fjellvik Software              3          2078            121            1377
  reader: Arvika Retail                  3          2047            109            1352
  reader: Saltö Energi                   3          2069            112            1370
  total                                 14          9559           1174            1377
(the same four-line ranking)

same answer: True
input tokens: 9559 against 5197, 1.8 times as many
largest prompt: orchestrator 1066, single agent 4441
model calls end to end, one agent: 3 (about 24s at 8s a call)
model calls end to end, sub-agents in sequence: 14 (about 112s at 8s a call)
model calls end to end, sub-agents in parallel: 5 (about 40s at 8s a call)
```

(The question line and the repeated ranking are trimmed. The 8 seconds per model call is an assumed figure, used only to turn call counts into rough waiting time.)

Both versions give the same correct answer. Read the rest of the numbers carefully, because they are not what the pattern's reputation suggests.

**Tokens: 1.8 times as many.** The filings were read once in both versions. The extra comes from overhead that every agent pays separately: each of the five agents sends its own system prompt and tool descriptions on every call; each sub-agent spends a call listing filings and a call writing a summary; the orchestrator writes four briefs (most of its 718 output tokens, and output tokens are the expensive kind) and then reads four summaries. Fourteen model calls replaced three.

**Latency: slower, even in parallel.** Running the sub-agents in parallel cuts the end-to-end chain from 14 model calls to 5, which is the gain fan-out promises. But the single agent needed only 3, because it was already reading in parallel with parallel tool calls. Fan-out beats one agent on time when each sub-task is itself a long sequence of steps. It does not beat an agent that can issue independent lookups in one turn.

**Largest prompt: a quarter the size.** The orchestrator never sees more than 1,066 tokens; the single agent's final call carries 4,441, all twelve reports. This is context isolation doing its job, and it is the number that changes as the task grows. With forty companies the single agent's last prompt would be around ten times larger, every figure competing for attention with 119 other reports' worth of boilerplate. The orchestrator's would grow only by four lines per company.

So at this size the single agent wins on cost and time, and the two tie on quality. That is the honest result for a small task, and it is the common case.

The comparison also depends on how well the single agent works. Exercise 1 reruns it reading one report per turn, as a model without parallel tool calls would:

```text
$ python -m ch11.solutions.ex1_sequential_single
                                     model calls  input tokens
single agent, 12 reads in one turn             3          5197
single agent, one read per turn               14         32445
orchestrator + 4 sub-agents                   14          9559
prompt size per call, one read per turn: [209, 539, 852, 1178, 1499, 1825, 2162, 2487, 2805, 3125, 3449, 3771, 4103, 4441]
```

Now the single agent costs 32,445 input tokens, more than three times the multi-agent version, because every report it has read is sent again on every later call. Sub-agents avoid that by throwing their history away. Prompt caching (chapter 7) reduces the price of re-sent history but not its effect on attention. The lesson is to measure your own task with your own model's behaviour before quoting a multiplier.

One published data point for larger systems: Anthropic's engineering post "How we built our multi-agent research system" (13 June 2025) reports that agents typically use about 4 times the tokens of a chat interaction and multi-agent systems about 15 times. Those sub-agents do open-ended web research with many steps each, a much heavier pattern than four filing readers. The same post says the approach suits valuable tasks with heavy parallelisation and information exceeding one context window, and fits poorly where agents need shared context or have many dependencies between them.

## What crosses the boundary, and what is lost

The sub-agent starts with nothing. It has not seen the user's question, the orchestrator's plan, or what the other sub-agents are doing. It has the brief. Whatever the brief leaves out, the sub-agent fills in by guessing.

On the way back, the loss runs the other way. The orchestrator sees a summary. It cannot see that the sub-agent read only one of three filings, that a figure came from the wrong period, or that a number was an estimate. A summary is fluent whether or not the work behind it was sound.

### A vague brief

Nothing in the orchestrator's prompt so far says how to brief. The scripted orchestrator's behaviour depends on that: without briefing rules in its system prompt it writes the brief a model writes by default, which is short, because to the orchestrator the task is obvious.

```text
$ python -m ch11.vague_brief
WITHOUT briefing rules
  brief sent for Nordholm Industrier:
    Research Nordholm Industrier.
  filings that sub-agent read: ['NORD-2026-Q3']
  summary it returned:
    Nordholm Industrier is active in industrial pumps and valves. In its latest interim report (Q3 2026) net sales were SEK 2,190 m and the operating margin was 12.8%. The board does not publish a numerical forecast and expects market conditions to remain broadly similar. Overall the company appears to be performing in line with its plan.
  final report:
    Margin comparison, 2026, strongest first:
    1. Fjellvik Software: operating margin 13.0% in Q3; performing in line with plan.
    2. Nordholm Industrier: operating margin 12.8% in Q3; performing in line with plan.
    3. Saltö Energi: operating margin 9.6% in Q3; performing in line with plan.
    4. Arvika Retail: operating margin 3.2% in Q3; performing in line with plan.
  cost: 14 model calls, 5120 input tokens
```

The sub-agent did a reasonable job of the task it was given. "Research Nordholm" has no metric and no period, so it read the latest report and wrote a general overview. Gross margin is not in it. The orchestrator, holding four overviews and a question about margins, ranked the companies by the margin figure it had. The report is a ranking of Q3 operating margin levels, presented as the answer to a question about gross margin trends. Fjellvik, whose gross margin fell 4.1 points, is ranked first.

Every figure in that report is true and traceable to a filing. Nothing errored. A check that each number appears in a source would pass. This is the characteristic multi-agent failure: the loss happens at the boundary and neither side can see it. A live orchestrator might notice the gap and re-delegate, at the price of a second round. It might also do what this one did.

### Writing a good brief

The fix is in the orchestrator's system prompt:

```python
BRIEFING_RULES = (
    "\n\nEvery brief must state: the goal and what it is for; the exact metric and periods; "
    "what to return and in what form, with a length limit; and what to do when something is missing."
)
```

```text
WITH briefing rules
  brief sent for Nordholm Industrier:
    Find the gross margin of Nordholm Industrier for each of Q1, Q2 and Q3 2026 from its interim reports, and the reason management gives for the change. This feeds a four-company comparison of margin trends, so I need the three percentages exactly as reported, not a general overview. Reply in at most four lines: the three figures, the Q1 to Q3 change in points, management's reason in one sentence, and the filing ids you used. If a figure is missing, say which one; do not estimate.
  filings that sub-agent read: ['NORD-2026-Q1', 'NORD-2026-Q2', 'NORD-2026-Q3']
  summary it returned:
    Nordholm Industrier gross margin 2026: Q1 34.1%, Q2 35.0%, Q3 36.4% (Q1 to Q3: +2.3 points).
    Reason given in the Q3 report: the price increases now cover the full order book and steel costs fell 8% from the first quarter.
    Sources: NORD-2026-Q1, NORD-2026-Q2, NORD-2026-Q3. Not found: nothing.
  cost: 14 model calls, 9559 input tokens
```

(The final report, omitted here, is the correct ranking from the comparison above.) A brief that works has these parts:

1. **The goal, and what the result is for.** "This feeds a four-company comparison of margin trends" tells the sub-agent which details matter.
2. **The exact scope.** The metric, the periods, the entity. Also what is out of scope, when sub-agents could overlap.
3. **What is already known.** Anything the orchestrator has learned that saves the sub-agent from rediscovering it, such as file ids or a dead end.
4. **The output format and a length limit.** The summary lands in the orchestrator's context, so its size is the orchestrator's cost. Ask for sources, so the result can be checked.
5. **What to do when stuck.** "Say which figure is missing; do not estimate." Without this a sub-agent returns something plausible.

The Anthropic post cited above lists the same needs: an objective, an output format, guidance on tools and sources, and clear task boundaries. A good brief runs to several sentences, and the orchestrator has to be told so, because its default is one line. Read the briefs in your transcripts the way chapter 3 had you read tool calls. They are the first place to look when a multi-agent system gives a wrong answer.

On the return path, ask for structure: fixed lines or JSON with fields for the result, the sources and what was not found. "Not found: nothing" looks redundant until the day it says "Not found: Q2".

## Failure modes

**Lost context.** The vague brief above. Also its mirror image: the sub-agent finds an important caveat and its summary drops it.

**Duplicated work.** Two sub-agents with overlapping briefs do the same research, or the orchestrator repeats what a sub-agent did because the summary did not say it was done. The Anthropic post describes sub-agents duplicating each other's searches when task descriptions were too short to divide the work.

**Conflicting edits.** Two sub-agents that write, to the same file, record or document, each unaware of the other. Either partition what each may write, or keep writing in one agent and let sub-agents only read and report. Read-only fan-out, as in this chapter's case, is safe for this reason.

**Runaway spawning.** An orchestrator that is not getting what it needs asks again. Exercise 3 scripts one that writes vague briefs, sees that the summaries lack gross margin, and re-delegates with the same briefs:

```text
$ python -m ch11.solutions.ex3_spawn_budget
no cap (step limit 40 only)  sub-agents run: 40  input tokens:  64240  stop: max_steps
   final: (none: the run was cut off)
cap of 8 sub-agents          sub-agents run:  8  input tokens:  11680  stop: final
   final: I could not get gross margin figures for the four companies, so I cannot rank them. The research briefs need to ask for gross margin by quarter.
```

A step limit alone let it run 40 sub-agents and end with no answer. A budget on sub-agents per task, enforced inside the tool and returned as an error the model can read, stopped it at 8 and produced an honest failure. Set three limits in code: sub-agents per task, nesting depth (the simplest rule is that sub-agents get no delegation tool), and total tokens across the whole tree. A per-agent limit does not bound the total.

**Harder debugging.** One wrong answer now has five transcripts behind it. Record every sub-run under its parent's id so that you can open the brief, the sub-agent's steps and the summary side by side (chapter 14 covers tracing).

## When one agent is better

Default to one agent. From the measurements above:

- If everything the task needs fits comfortably in one context and independent lookups can be issued as parallel tool calls, one agent is cheaper, faster and has no boundary at which to lose information.
- If the steps depend on each other, as in most coding work where an edit in one file constrains the next, splitting means passing state back and forth in prose. One agent with good context engineering (chapter 7: trimmed tool results, compaction, notes in files) does better.
- If the task is small, the fixed overhead per agent dominates.

Split when a reason from the first section holds and you can show it: the single agent's context is filling with material it needs only briefly; the sub-tasks are independent and long enough for parallelism to pay; the tools must be separated for safety; or a cheaper model has been tested on the sub-task. Then compare the two designs on the same eval set for quality, tokens and latency, as this chapter did on one question.

## Agent-to-agent protocols

Everything so far runs inside one program that you wrote. A different problem is calling an agent built by another team or company, in another framework, behind a network API. The **A2A** (Agent2Agent) protocol is an open standard for that. Its documentation (a2a-protocol.org, specification v1.0, checked 11 December 2026) describes it as a protocol for communication between "opaque agentic applications", developed under Linux Foundation governance. An agent publishes an Agent Card, a JSON document giving its identity, endpoint, skills and authentication requirements. A client sends it messages over HTTP using JSON-RPC, and for longer work the agent returns a Task, a stateful unit with an id and a lifecycle that the client can poll, stream or receive webhook updates for. The site states the relationship to MCP (chapter 4) in one line: MCP connects an agent to tools and data, A2A connects it to other agents. From your orchestrator's side a remote A2A agent is still a tool that takes a brief and returns a result. Everything in this chapter about briefs applies, and so does everything in chapter 15 about not trusting what comes back. You do not need A2A between agents inside your own process.

## Tool walkthrough: the OpenAI Agents SDK

The OpenAI Agents SDK (`openai-agents`) is a Python library whose two multi-agent features are the patterns above: agents as tools and handoffs. I read its documentation at `openai.github.io/openai-agents-python/` (the pages on tools, handoffs, models and orchestrating multiple agents) on 11 December 2026, and ran the code below with version 0.26.2.

The SDK normally calls OpenAI models, but an agent's `model` can be any object implementing the SDK's `Model` interface. `ch11/openai_agents_demo.py` contains `ScriptedSDKModel`, an adapter of about 50 lines that puts this chapter's scripted policies behind that interface, so the demo ran offline with no account. I also called `set_tracing_disabled(True)`, because the SDK's tracing uploads to OpenAI and needs a key. With a real model you delete the adapter and pass a model name.

Agents as tools:

```python
list_filings = function_tool(kvartal.list_filings)
read_filing = function_tool(kvartal.read_filing)

reader = Agent(name="Filing reader", instructions=READER_SYSTEM, tools=[list_filings, read_filing], model=reader_model)
lead = Agent(
    name="Lead analyst",
    instructions=ORCHESTRATOR_SYSTEM + BRIEFING_RULES,
    tools=[reader.as_tool(tool_name="research_company", tool_description="Send one analyst to read one company's filings. They know nothing except the brief you write.")],
    model=lead_model,
)
result = await Runner.run(lead, QUESTION)
```

`function_tool` replaces `agentkit`'s `@tool`: it builds the schema from the function's signature and docstring. `reader.as_tool(...)` replaces the `research_company` function: it wraps a nested run of the reader and returns its final output to the caller. By default the tool takes one string argument called `input`, which is the brief. `Runner.run` replaces `run_agent`. The documentation notes that the nested run does not inherit the parent's conversation, which is the context isolation described above. `as_tool` also accepts `max_turns` to bound the nested run and `custom_output_extractor` to reshape what comes back.

Handoffs:

```python
billing = Agent(name="billing", handoff_description="Subscription and invoice questions.",
                instructions="You handle Kvartal subscription and invoice questions.",
                tools=[function_tool(lookup_invoice)], model=billing_model)
front_desk = Agent(name="front_desk", instructions="Decide who should handle the message and transfer it. Do not answer yourself.",
                   handoffs=[billing, research], model=ScriptedSDKModel(front_desk_policy))
result = await Runner.run(front_desk, "I was charged twice for Kvartal Pro this month. The invoice is INV-2291.")
```

Listing an agent in `handoffs` presents it to the model as a tool named `transfer_to_<agent name>`, the same convention `ch11/handoff.py` uses. The documentation says the receiving agent sees the entire prior conversation by default, and that `handoff(agent, input_filter=...)` lets you cut the history it receives; exercise 4 does the equivalent by hand.

```text
$ python -m ch11.openai_agents_demo
AGENTS AS TOOLS
Gross margin, Q1 to Q3 2026, most improved first:
1. Nordholm Industrier: 34.1% -> 36.4% (+2.3 points). Management: the price increases now cover the full order book and steel costs fell 8% from the first quarter.
...
last agent: Lead analyst
lead analyst: 2 model calls, 1122 input tokens
filing readers: 12 model calls, 6919 input tokens

HANDOFF
You're right: invoice INV-2291 shows two charges of SEK 4,900 on 1 November, and the second is a duplicate.
last agent: billing
billing agent: 2 model calls; items in the run: ['handoff_call_item', 'handoff_output_item', 'tool_call_item', 'tool_call_output_item', 'message_output_item']
```

The call counts match the plain version: 2 for the lead, 3 for each of four readers. The token figures are lower than in `compare.py` only because my adapter does not count the tool schemas; do not compare them. `result.last_agent` shows the difference between the patterns: after agents-as-tools the lead analyst is still in charge, and after a handoff the billing agent is.

What the SDK adds over the plain version: the nested-run plumbing, tracing of the whole tree, sessions, guardrails and approval hooks. What it does not add: the briefs. They are still whatever the orchestrator's model writes, guided by your instructions. Nor does it cap sub-agent spawning for you beyond `max_turns`. The SDK's own guidance on choosing is the rule from the patterns section: agents as tools when one agent should own the final answer, handoffs when routing is itself part of the job.

**CrewAI** approaches the same ground from the role-based direction. According to its documentation (docs.crewai.com, the Crews concept page, checked 11 December 2026; I did not run it), you define agents with a `role`, a `goal` and a `backstory`, define tasks with a `description`, an `expected_output` and an assigned agent, and group them in a `Crew` that you start with `kickoff()`. The crew's `process` is sequential by default, which is the pipeline pattern, or hierarchical, where a manager agent (set with `manager_llm` or `manager_agent`) delegates tasks and validates results, which is the orchestrator pattern. It is quick to get a demo running. Check that the role split matches one of the four real reasons, and read the prompts the framework builds from those role fields, since they are the briefs. Other options with multi-agent support include LangGraph, Google ADK and Microsoft Agent Framework (chapter 9).

## Common mistakes

- **Splitting by job title.** Researcher, writer and editor agents that all need the same context. Split by context and independence.
- **One-line briefs.** The orchestrator knows the question and assumes the sub-agent does. Put briefing rules in the orchestrator's prompt and read the briefs it writes.
- **Trusting summaries.** A summary reads the same whether the work was thorough or not. Ask for sources and for an explicit list of what was not found, and check figures with a reviewer or with code where they matter.
- **Unstructured returns.** Free prose coming back forces the orchestrator to interpret. Ask for a fixed shape.
- **Sub-agents that write to shared state in parallel.** Keep writes in one agent or partition them.
- **No limit across the tree.** A step limit per agent does not bound the number of agents. Cap sub-agents per task, depth and total tokens.
- **Giving sub-agents the delegation tool.** Recursion with no depth limit.
- **Quoting a multiplier without measuring.** This chapter's task cost 1.8 times the tokens with sub-agents against an efficient single agent, and about a third of the tokens against an inefficient one.
- **Assuming parallel means faster.** Compare against a single agent that uses parallel tool calls.
- **Handing off the whole history by reflex.** The specialist pays for every token of the first agent's tool traffic. Filter, or pass a short note.

## Summary

A sub-agent is another run of the agent loop, started by a tool call, with its own messages, instructions, tools and possibly model. A brief goes in and a summary comes out; everything else stays isolated. That isolation keeps the orchestrator's context small and lets independent sub-tasks run in parallel, and it is also where information is lost, silently, in both directions. The good reasons to split are context isolation, parallelism, separate tools or permissions, and different models. The patterns are an orchestrator with sub-agents (built as agents-as-tools), handoffs for routing, pipelines, and a reviewer with fresh context. On Kvartal's four-company question the multi-agent version gave the same answer for 1.8 times the input tokens and more waiting time than a single agent using parallel tool calls, while keeping its largest prompt at a quarter of the size; against a single agent reading one document per turn it was three times cheaper. A vague brief produced a confident report that answered a different question with true numbers. Write detailed briefs, require structured returns with sources, cap spawning in code, and choose one agent unless you can measure why several are better.

## Terms introduced

- **sub-agent**: an agent run started by another agent to do part of its task, with its own messages, instructions and tools.
- **orchestrator**: the agent that splits a task, delegates parts to sub-agents and combines their results into the answer.
- **handoff**: transferring a conversation from one agent to another, which takes over and replies to the user.
- **agent as a tool**: a sub-agent wrapped so the calling agent invokes it like any tool and gets its final output back as the tool result.
- **brief**: the task description an orchestrator writes for a sub-agent, which is everything the sub-agent knows about the task.
- **context isolation**: keeping one agent's working material out of another's context window, so that only a brief and a summary pass between them.
- **fan-out**: sending several similar sub-tasks to sub-agents at once and merging what they return.
- **A2A**: the Agent2Agent protocol, an open standard for agents built by different parties to discover and call each other over a network.

## Interview questions

**1. What is a sub-agent, concretely?**

A second run of the agent loop, started from a tool call in the first. It gets a new message list containing only the brief, its own system prompt and tool set, and optionally a different model. When it finishes, its final text is returned to the caller as a tool result and the rest of its context is discarded.

**2. When is a multi-agent design justified?**

When at least one of four things holds and can be shown: sub-tasks need a lot of reading to produce a small result, so isolating them keeps the main context small; sub-tasks are independent and long enough that running them in parallel saves real time; different parts need different tools or permissions for safety; or a cheaper model is good enough for part of the work. "It mirrors how a team is organised" is not a reason.

**3. What is the difference between a handoff and an agent used as a tool?**

With an agent as a tool, the caller stays in control: it sends a brief, gets a result and writes the final answer. With a handoff, control and the conversation move to the other agent, which answers the user, and the first agent is done. Handoffs suit routing; agents as tools suit bounded sub-tasks. By default a handed-off agent sees the whole history, while a sub-agent sees only its brief.

**4. Your multi-agent research system returns a confident answer that misses the point of the question. Where do you look?**

At the briefs. The sub-agents only know what the orchestrator wrote, and a short brief such as "research company X" forces them to guess the metric, the period and the output. Then at the summaries: whether they state sources and what was not found. Fixes are briefing rules in the orchestrator's prompt (goal and purpose, exact scope, output format and length, what to do when stuck), structured returns, and a check of the final figures against sources.

**5. How much more does a multi-agent system cost?**

It depends on the task and the baseline, so measure. Each agent pays its own system prompt, tool descriptions, planning and summary-writing calls, and the orchestrator pays to write briefs and read summaries. In this chapter's small example that was 1.8 times the input tokens of an efficient single agent. Anthropic reported about 15 times the tokens of a chat interaction for its research system, against about 4 times for single agents. Isolation can also save tokens when the alternative is one agent re-sending a long history on every step.

**6. How do you stop an orchestrator from spawning sub-agents without end?**

Limits enforced in code. A maximum number of sub-agents per task, checked inside the delegation tool and returned as an error the model can read; a depth limit, most simply by not giving sub-agents the delegation tool; and a token budget summed across the whole tree. Per-agent step limits do not bound the total.

**7. Two sub-agents need to modify the same codebase. What goes wrong and what do you do?**

Each works from its own view and neither knows about the other's changes, so edits conflict or rest on stale assumptions. Options: keep all writes in one agent and use sub-agents only for read-only exploration; partition the work so the write sets do not overlap; or run them in sequence so the second sees the first's result. Tightly coupled work is usually better done by one agent.

**8. Does running sub-agents in parallel make the system faster?**

Faster than running the same sub-agents in sequence, yes. Not necessarily faster than one agent, which can issue independent tool calls in parallel within a turn and has no briefing and summarising calls. Fan-out wins on time when each sub-task is a long chain of dependent steps.

## Exercises

Solutions are in `code/ch11/solutions/`.

1. **A less efficient baseline.** Write a single-agent policy that reads one filing per turn, and compare its model calls and input tokens with the parallel-reading single agent and the multi-agent version. Print the prompt size of each call and explain the growth. Solution: `ex1_sequential_single.py`.

2. **A reviewer.** Add a reviewer sub-agent with its own context that receives the question and the draft report, re-reads the Q1 and Q3 filings for each company, and replies PASS or lists each wrong figure with its source. Test it on the correct report and on one where Arvika's Q3 margin has two digits swapped. What does the review cost in tokens? Solution: `ex2_reviewer.py`.

3. **A spawn budget.** Script an orchestrator that re-delegates with the same vague brief whenever the summaries lack the figures. Run it with only a step limit, then with a cap of 8 sub-agents enforced in the tool, and compare sub-agents run, tokens and the final answer. Solution: `ex3_spawn_budget.py`.

4. **A handoff filter.** Make the front desk fetch a long account record before transferring to billing. Measure the billing agent's prompt size with the whole history handed over and with a filter that keeps only user messages and plain assistant replies. What could the filter lose? Solution: `ex4_handoff_filter.py`.
