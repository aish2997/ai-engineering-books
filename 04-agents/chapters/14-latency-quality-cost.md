# Chapter 14: Latency, quality and cost trade-offs

## What you will learn

- Where an agent's time and money go, and how to read both from the run record.
- How to read a trace: one run laid out as timed, costed spans.
- The levers that cut latency and cost (fewer steps, parallel tool calls, less context, shorter output, reasoning effort, model routing, prompt caching, streaming, batch) and what each one does and does not move.
- Why every lever is an experiment that can lower quality, and how to catch that with a fixed set of tickets.
- How to set budgets that stop a runaway run, and targets that a check can pass or fail.

An agent that works is not yet an agent you can ship. The first version usually answers correctly, takes half a minute and costs several times what anyone planned. This chapter is about closing that gap without breaking what works.

Three quantities pull against each other. **Latency** is the time from the user's request to the answer. Cost is what the model calls add up to. Quality is whether the task was done correctly. You can nearly always improve one by giving up another: a smaller model is faster and cheaper and makes more mistakes; more reasoning is more accurate and slower. Some changes improve two at once and cost nothing, and those come first. In both cases the rule is the same: you measure all three on the same set of tasks before and after each change. Guessing fails here because the effects are not intuitive. In this chapter one lever cuts cost by 59% and barely changes latency, and another does the opposite.

All code is in `code/ch14/`. Run it from the `code/` folder.

## What the numbers in this chapter are

The book's scripted model answers instantly and costs nothing, so `ch14/meter.py` gives it a clock and a bill.

The prices are real. They are Anthropic's published API prices, read from the pricing page (`platform.claude.com/docs/en/about-claude/pricing`) on 1 December 2026, in US dollars per million tokens (a token, as chapter 1 explained, is the unit of text a model reads and writes, roughly four characters of English):

```python
PRICES: dict[str, Price] = {
    "claude-opus-5-5": Price(input=4.00, output=20.00, cache_write=5.00, cache_read=0.20),
    "claude-sonnet-5-5": Price(input=2.00, output=10.00, cache_write=2.50, cache_read=0.10),
    "claude-haiku-5-5": Price(input=0.10, output=0.50, cache_write=0.125, cache_read=0.01),
}
```

Prices change; check the page before you use these. Two facts in the table hold across providers and matter for the rest of the chapter: output tokens cost about five times as much as input tokens, and the small model is far cheaper than the large one (here 40 times).

The durations are invented. A speed table says how fast each simulated model reads input and writes output, and a second table gives each tool a typical duration, with a little random variation and an occasional very slow call. They are plausible, and they are not measurements of any model or service. So every latency figure and every cost-per-ticket figure below is the book's illustration. What carries over to your system is the method and the direction of each effect, not the values.

The agent's behaviour is scripted too. Each configuration really changes the system prompt, the tool results, the model and the cache, and the token counts follow from that. The scripted model then reads the same configuration to decide how to behave: whether it re-checks policy, whether it asks for three lookups in one turn, whether it forgets the restocking fee. With a live model you would make the prompt change and then find out by measurement whether the behaviour followed. Sometimes it does not.

## Where the time goes

An agent run is a sequence of model calls with tool calls between them. Each model call has three parts:

1. Waiting for the first token of output. The request travels, queues, and the model reads the whole input. This is the **time to first token (TTFT)**. It grows with the size of the input.
2. Reasoning, if the model thinks before it answers. Those thinking tokens are generated like any other output; you wait for them.
3. Writing the visible output, token by token. A model's output speed is roughly constant, so time here is proportional to output length.

Tool calls add their own time: a database lookup in tens of milliseconds, a payment provider in a second or more.

Two things follow. Output tokens are slow: writing 300 tokens can take longer than reading 30,000. And steps are sequential. The model cannot ask for the refund until it has seen the order, so each step waits for the one before, and total latency is close to the number of model calls multiplied by the time per call. A run with five model calls is slow even when every call is quick.

## Where the money goes

A model call is billed for input tokens and output tokens. The API is stateless (chapter 2): every call re-sends the system prompt, the tool descriptions and the whole conversation so far. So a run with five model calls pays for the system prompt five times, and for the first tool result four times. Input grows with every step, and the total input over a run grows roughly with the square of the number of steps.

In a chat application output often dominates the bill. In an agent it is usually the other way round: many calls, each with a large input and a small output (a tool call is a few dozen tokens). Input tokens re-sent on every step are where the money goes.

## Case: Helpline's agent takes 38 seconds

Helpline is the support agent for an online electronics shop. The first production version resolves tickets correctly. Support leads complain that customers wait too long, and finance asks why each ticket costs about eight cents when the plan said one.

The team builds a fixed set of traffic to measure on: ten kinds of ticket (an order-status question, a shipping question, returns of opened and unopened items, a refund over the $200 limit, a cancellation, and so on), weighted into a mix of 40. Each ticket carries the state the shop must be in afterwards. A ticket counts as resolved only if the refunds, escalations, order statuses and addresses in the shop's records match that state, and the reply says what it had to say. The agent's own claim of success is not consulted.

### Measuring from the run record

The run record from chapter 2 already counts model calls and tokens. To get time and cost per step, wrap the two things the loop calls. `MeteredModel` wraps the model and `metered_tools` wraps the tools; each call appends a record with a start, an end, token counts and a cost. The cost of one call is arithmetic on the price table:

```python
def cost_of(model: str, uncached: int, written: int, cached: int, output: int, batch: bool = False) -> float:
    p = PRICES[model]
    dollars = (uncached * p.input + written * p.cache_write + cached * p.cache_read + output * p.output) / 1_000_000
    return dollars * (BATCH_DISCOUNT if batch else 1.0)
```

Because the wrappers have the same interface as what they wrap, the unchanged `run_agent` from chapter 2 runs on top of them. In production you do the same with real clocks: record the wall-clock time around each call and read the token counts from the API response.

A single latency number hides the customers who wait longest, so report percentiles. The median, or p50, is the value half the runs are at or below. The **p95** is the value 95% of runs are at or below: one customer in twenty waits longer than that. Targets are usually set on p95 or p99 because an average can look fine while the slow tail is terrible.

Cost is reported per ticket and per resolved ticket. **Cost per task** (here, cost per resolved ticket) is total spend divided by the number of tasks completed correctly. It is the honest unit, because a cheap run that fails still cost money and now a human must do the work.

```text
$ python -m ch14.baseline
prices: Anthropic API, checked 2026-12-01; durations: simulated

ticket            n model calls tool calls median s slowest s  $/ticket
status            8           3          2     22.3      24.9    0.0564
outside-window    2           3          2     19.6      20.6    0.0567
shipping          6           3          2     20.7      23.0    0.0545
return-unopened   6           5          4     34.2      38.5    0.0951
two-items         3           5          4     36.5      39.5    0.0961
return-opened     4           5          4     33.5      40.5    0.0953
address           3           5          4     34.7      34.9    0.0911
cancel            3           5          4     31.5      32.0    0.0941
over-limit        2           5          4     31.9      33.8    0.0951
three-lookups     3           5          4     32.9      33.5    0.0970

configuration                      resolved  calls  p50 s  p95 s 1st text  $/ticket $/resolved
baseline                              40/40    4.2   31.9   38.5     28.4    0.0792     0.0792

time:  model calls 1093 s (94%), tool calls 75 s (6%)
money: input 616,904 tokens $2.47 (78%), output 35,003 tokens $0.70 (22%)
       of the input, 135,191 tokens were sent on the first call of a run; the other 481,713 (78%) are re-sent history and prompt
```

All 40 tickets are resolved. (A real baseline would not be perfect; the script is, which keeps the comparison simple.) The p95 is 38.5 seconds and a ticket costs 7.9 cents. At 200,000 tickets a month that is about $15,800.

The last three lines say where to look. Model calls are 94% of the time, so making tools faster would achieve almost nothing. Input is 78% of the money, and 78% of that input is the prompt and history sent again on later calls. And a question as simple as "where is my order" takes three model calls and two tool calls.

### Reading a trace

Totals tell you that a run is slow. A trace tells you why. A **trace** is the record of one run as a set of spans, and a **span** is one timed unit of work inside it: a model call, a tool call, or a group of them. Each span has a start, a duration and, for model calls, tokens and cost. Laid out on a timeline, the spans show the shape of the run.

```text
$ python -m ch14.trace_view
configuration: baseline
trace: two-items #3   34.4 s   $0.0961   resolved: True
  span                                      start  secs     in cached  out       $  timeline
  model opus-5-5: lookup_order                0.0   5.0   3386      0  168  0.0169  #####
    tool lookup_order                         5.0   0.4                                  #
  model opus-5-5: get_policy                  5.4   5.8   3731      0  167  0.0183       ######
    tool get_policy                          11.2   0.2                                        #
  model opus-5-5: issue_refund               11.4   4.9   3771      0  186  0.0188             #####
    tool issue_refund                        16.4   1.7                                              ##
  model opus-5-5: lookup_order               18.0   5.1   3838      0  168  0.0187                    #####
    tool lookup_order                        23.1   0.4                                                     #
  model opus-5-5: final answer               23.5  10.8   4183      0  333  0.0234                          ###########
  first text shown to the customer at 29.8 s
```

Read a trace with four questions.

*Is the shape a staircase?* Here it is: five model calls, strictly one after another. Every step you remove takes a whole stair away.

*Does every step earn its place?* The second step fetches the refunds policy, which the system prompt already states. The fourth looks the order up again after the refund succeeded. Neither changes what the agent does. They come from two lines in the prompt ("always check the policy", "look the order up again to confirm").

*What is in the input?* The first call sends 3,386 tokens before the customer's sentence has been considered: a system prompt with a style guide, a product catalogue and ten worked examples. The `in` column then grows by about 350 tokens after each lookup, because the order tool returns the shop API's raw payload with warehouse and carrier data.

*Where is the output?* Each call writes about 168 tokens to make a tool call that needs about 10. The rest is reasoning, at the highest effort setting. The final answer is 333 tokens and takes 10.8 seconds, because it ends by reciting the whole policy. The customer sees nothing at all until 29.8 seconds.

## The levers

Each lever below was applied on top of the previous ones and measured on the same 40 tickets.

```text
$ python -m ch14.levers
configuration                      resolved  calls  p50 s  p95 s 1st text  $/ticket $/resolved
baseline                              40/40    4.2   31.9   38.5     28.4    0.0792     0.0792
+ fewer steps                         40/40    2.7   20.9   26.9     17.6    0.0509     0.0509
+ parallel tool calls                 40/40    2.5   19.7   24.2     16.3    0.0483     0.0483
+ trimmed context                     40/40    2.5   18.0   22.4     14.6    0.0196     0.0196
+ short answers                       40/40    2.5   14.8   19.0     14.6    0.0168     0.0168
+ effort medium                       40/40    2.5    9.0   12.6      8.8    0.0122     0.0122
+ routing (router v1)                 38/40    2.6    3.5   12.3      3.4    0.0057     0.0060
+ routing (router v2)                 40/40    2.5    3.5   12.3      3.4    0.0062     0.0062
+ prompt caching                      40/40    2.5    3.3   11.9      3.2    0.0028     0.0028
+ status line, streamed               40/40    2.5    3.4   12.1      1.1    0.0029     0.0029

experiments that were measured and rejected
configuration                      resolved  calls  p50 s  p95 s 1st text  $/ticket $/resolved
x effort low everywhere               29/40    2.6    6.3    8.6      6.2    0.0098     0.0135
x small model everywhere              29/40    2.6    3.9    5.2      3.9    0.0003     0.0004

tickets router v1 got wrong
  outside-window  routed to claude-haiku-5-5  ['lookup_order', 'issue_refund']  final: I've refunded $152.15 for the headphones.
  outside-window  routed to claude-haiku-5-5  ['lookup_order', 'issue_refund']  final: I've refunded $152.15 for the headphones.
```

`calls` is the average number of model calls the agent makes per ticket. `1st text` is the median time until the customer sees any text.

### Fewer steps

Removing a step removes a full model call: its time to first token, its output, and one more re-send of everything. Helpline replaces the two cautious prompt lines with "the rules above are the complete returns policy" and "a successful tool result is the confirmation". Model calls per ticket fall from 4.2 to 2.7, the median from 31.9 to 20.9 seconds, and cost by 36%. This is nearly always the largest single lever and it is free of quality risk when the removed steps were redundant. Other ways to cut steps: put facts the agent always needs into the prompt instead of behind a tool, and merge tools that are always called together (chapter 3).

### Parallel tool calls

A model can ask for several tools in one turn (chapter 2), and your loop can run them at the same time. Both halves are needed. If the model asks for three lookups in one turn and the loop runs them one after another, you save two model calls and no tool time. If the loop is concurrent and the model asks one at a time, you save nothing.

The gain depends on how often the work has independent parts. In this mix only the "status of two orders and the warranty" ticket does, three tickets in forty, so the median barely moves. For a research agent that reads twelve filings, it is the main lever. Only reads should run in parallel without thought; two writes at once need the care chapter 10 describes.

### Trimming context

The system prompt drops the style guide, the catalogue and the worked examples, and the order tool returns only the fields the agent uses. Cost per ticket falls from 4.8 cents to 2.0, a 59% cut, because input tokens were most of the bill and are multiplied by every step. Latency falls by under 10%: reading input is fast compared with writing output. Trimming is a cost lever much more than a speed lever.

It is also the lever most likely to remove something that mattered. Those worked examples may be the reason the agent handles the restocking fee correctly. The resolution column is what tells you. Chapter 7 covers what to keep in context and what to load on demand.

### Output length

Output is the slow, expensive kind of token. An instruction to answer in two sentences cuts the final answer from about 170 visible tokens to about 25, and the median falls from 18.0 to 14.8 seconds. Note what did not change: `1st text` is still 14.6 seconds. Shorter answers end sooner; they do not start sooner.

The same applies to tool calls. A tool that takes a 500-token free-text argument makes the model write 500 tokens on every call.

### Reasoning effort as a dial

Chapter 5 introduced reasoning effort: a setting for how much the model thinks before it answers. Here it is a dial with a price. Thinking tokens are billed as output and generated at output speed, on every call of the run. Moving Helpline from high to medium cuts the median from 14.8 to 9.0 seconds, the largest latency gain after removing steps, and the resolution rate holds.

Turning the dial to low everywhere does not hold: 29 of 40. The eleven failures are all complex tickets: the agent refunds an opened item in full, or issues a $329 refund itself instead of escalating. It is also not cheaper where it counts. Cost per ticket falls to $0.0098, but cost per resolved ticket rises to $0.0135, above the medium setting's $0.0122, because eleven tickets were paid for and not resolved. That is the **reasoning effort dial** in one row: set it per kind of task, by measurement, and judge it by cost per resolved task.

### Smaller models and routing by difficulty

Running everything on the small model is by far the cheapest configuration in the table, has the best p95, and resolves 29 of 40. It is rejected for the same reason.

But more than half of the tickets are status questions, shipping questions, cancellations and address changes, and the small model handles all of those correctly. **Model routing** means choosing the model per request: a cheap first step classifies the ticket, simple ones go to the small model at low effort, the rest go to the large one.

```python
def route(ticket: Ticket, cfg: Config, trace: Trace, cache: PromptCache | None) -> tuple[str, str]:
    """Pick the model and the effort for this ticket: (model, effort)."""
    if cfg.router is None:
        return cfg.model, cfg.effort
    router = MeteredModel(get_model(ScriptedModel(_router_policy, name=SMALL)), trace, SMALL, "low", cache,
                          label="router", visible=False)
    label = router.complete(ticket.text, system=ROUTER_PROMPT[cfg.router]).text.strip().lower()
    return (SMALL, "low") if label == "simple" else (LARGE, cfg.effort)
```

The router is itself a model call with its own error rate, and its errors become the agent's errors. Router v1 was told that refunds and returns are complex. A customer who wrote "can I still send back the headphones" used neither word, was routed to the small model, and got a $152.15 refund on an order delivered 43 days ago. The table shows it as 38 of 40. The fix was a better router prompt ("wants money back or wants to send an item back, in any wording"), and the failing ticket stays in the set so the mistake cannot return unnoticed.

Two more things to notice. The median fell to 3.5 seconds while the p95 stayed at 12.3: routing speeds up the easy majority and does nothing for the hard tickets, which are the tail. And a routing mistake is not symmetric. Sending a simple ticket to the large model wastes a cent; sending a complex one to the small model refunds money that should not be refunded. Bias the router towards the large model.

The same idea applies inside a run: use a small model for sub-tasks such as classification, extraction or summarising a long tool result, and keep the large model for the decisions.

### Prompt caching

Prompt caching (chapter 7) lets the provider keep the processed form of a prompt prefix, so that a later call starting with the same prefix pays a fraction of the price for that part. An agent loop is the ideal case, because each call's input begins with the whole of the previous call's input. On the models in the price table, reading from the cache costs 5% to 10% of the normal input price, and writing to it costs 25% more than normal.

Cost per ticket falls from $0.0062 to $0.0028. The trace at the end of the case shows it: of 938 input tokens on the last call, 872 are read from cache.

Three cautions. Caching comes after trimming, not instead of it: cached tokens still fill the context window and still cost something. A prefix below a minimum length is not cached at all (512 tokens for the three models above, per the provider's documentation on the same date; the router's 69-token prompt never caches). And the first call of a run pays the write premium, so a workload of single-call requests with a cold cache costs more with caching on. Exercise 1 works that out.

### Streaming and time to first token

Everything so far shortens the run. Streaming changes how the wait feels. With streaming, the API sends tokens as they are generated, and the user starts reading while the model is still writing. Total time is unchanged.

In an agent, streaming the final answer is not enough, because the final answer starts after all the tool steps. What matters to the user is the time until the first visible text of the whole run. Helpline adds one prompt line asking the agent to say what it is checking before its first tool call, and streams that line. Median time to first text falls from 3.2 to 1.1 seconds. Total latency is slightly higher, since the line is extra output. A typing indicator or a "checking your order" status driven by tool-call events does a similar job without any model output.

### Batch processing for work nobody is waiting on

Some agent work has no user waiting: nightly quality summaries of closed tickets, re-labelling a backlog, running the eval set. Providers offer a batch interface for this: you submit many requests, results arrive within hours, and the price is lower. Anthropic's Batch API halves input and output prices (same page, same date).

```text
$ python -m ch14.batch
model claude-opus-5-5: $4.00 in / $20.00 out per million tokens; batch discount 50%
average job: 532 input tokens, 120 output tokens
per ticket:  standard $0.00453   batch $0.00226
per night (12,000 tickets):  standard $54.34   batch $27.17
```

The design question is which of your work can wait, and whether it is a single call per item. A multi-step agent run fits batch badly, since each step would wait for a batch to finish.

## Budgets and hard limits

The levers improve the typical run. A budget protects you from the abnormal one. A **budget** is a hard limit on what one task may consume (dollars, seconds, steps), enforced by the loop. Chapter 2's step limit is one; cost and time limits work the same way, checked before every model call:

```python
def exceeded(self, trace: Trace, steps: int) -> str | None:
    if trace.cost >= self.max_cost:
        return f"cost budget ${self.max_cost:.2f} reached"
    if trace.seconds >= self.max_seconds:
        return f"time budget {self.max_seconds:.0f} s reached"
    if steps >= self.max_steps:
        return f"step limit {self.max_steps} reached"
    return None
```

Here the order service is down and a scripted agent retries the lookup for as long as it is allowed:

```text
$ python -m ch14.budget
step limit only (60 steps)
  stop: budget: step limit 60 reached
  model calls 60, tool calls 60, 338.1 s, $0.5387
  customer sees: I couldn't complete this just now, so I've passed it to a colleague who will reply by email.
  escalations: ['agent stopped: budget: step limit 60 reached']

budget: $0.02 and 15 seconds per ticket
  stop: budget: time budget 15 s reached
  model calls 3, tool calls 3, 15.3 s, $0.0178
  customer sees: I couldn't complete this just now, so I've passed it to a colleague who will reply by email.
  escalations: ['agent stopped: budget: time budget 15 s reached']
```

With only a generous step limit, one ticket takes five and a half minutes and costs 54 cents, nearly 200 times what a ticket costs after tuning. During an outage every ticket does this at once.

Three design points. The limit lives in code; a prompt line saying "do not spend more than two cents" is a request. What happens at the limit is also decided in code: here the ticket is escalated and the customer gets a fixed message. And set the budget well above normal runs. Exercise 3 puts a 5-second limit on the tuned agent and the resolution rate falls from 40 to 25 of 40. A budget is for the runaway, not for meeting the latency target. Above the per-task budget, keep a spending alert per day at the account level for whatever the budgets miss.

## Targets, checked by an eval

"Faster and cheaper" is not a target. A target has a metric, a threshold and a set of tasks it is measured on. Helpline's four:

```text
$ python -m ch14.check_targets
baseline
  PASS  resolution rate                 1.0000  (target >= 1.0)
  FAIL  p95 latency (s)                38.4977  (target <= 15.0)
  FAIL  p50 time to first text (s)     28.4330  (target <= 2.0)
  FAIL  cost per resolved ticket ($)    0.0792  (target <= 0.01)
+ routing (router v1)
  FAIL  resolution rate                 0.9500  (target >= 1.0)
  PASS  p95 latency (s)                12.3268  (target <= 15.0)
  FAIL  p50 time to first text (s)      3.3929  (target <= 2.0)
  PASS  cost per resolved ticket ($)    0.0060  (target <= 0.01)
...
+ status line, streamed
  PASS  resolution rate                 1.0000  (target >= 1.0)
  PASS  p95 latency (s)                12.1440  (target <= 15.0)
  PASS  p50 time to first text (s)      1.1262  (target <= 2.0)
  PASS  cost per resolved ticket ($)    0.0029  (target <= 0.01)

ship
```

(Two rejected configurations are cut from the listing.) The script exits with a failure status when the configuration you intend to ship misses a target, so it can run in CI on every change to the prompt, the tools or the model. The quality target is stated first and as a floor: no lever is accepted if resolution drops. Router v1 would have passed a review that looked only at speed and cost.

Outcome for the case: p95 from 38.5 to 12.1 seconds, median from 31.9 to 3.4, first text at 1.1 seconds, and cost per resolved ticket from 7.9 cents to 0.3, with the resolution rate unchanged on this set. The same ticket as before, traced under the final configuration:

```text
$ python -m ch14.trace_view final
configuration: + status line, streamed
trace: two-items #3   16.9 s   $0.0070   resolved: True
  span                                      start  secs     in cached  out       $  timeline
  model router: final answer                  0.0   0.5     69      0   21  0.0000  #
  model opus-5-5: lookup_order                0.5   3.1    748    726   88  0.0020  #######
    tool lookup_order                         3.5   0.3                                    #
  model opus-5-5: issue_refund                3.9   3.4    872    748   96  0.0027          #######
    tool issue_refund                         7.3   6.1                                            #############
  model opus-5-5: final answer               13.4   3.5    938    872   91  0.0023                              #######
  first text shown to the customer at 3.1 s
```

Three model calls instead of five, inputs a quarter of the size and mostly cached, and a cost of 0.7 cents instead of 9.6. This run is also one of the slowest in the set, and the trace shows why: the payment provider took 6.1 seconds on a call that usually takes 1.4. The p95 moved least of all the numbers because the tail is now complex tickets on the large model plus the occasional slow tool call, and no model lever touches a slow tool. Exercise 2 looks at that.

### A short note on evaluating agents

An eval is a fixed set of tasks with a way to score each run, executed again after every change. For agents, three things are scored.

- **Task completion.** Check the final state of the world against the expected state, as `resolved` does here, not the agent's description of what it did.
- **Trajectory.** The sequence of tool calls (chapter 2). Useful for catching wasteful or forbidden steps, but do not demand one exact path when several are valid.
- **Cost.** Steps, tokens, dollars and seconds per task, with the percentiles above.

With a live model, runs vary, so each task is run several times and you compare rates, not single results; 40 tickets run once is too few to detect a drop of a few points. Book 5 of this series covers building eval sets, scoring, statistics and agent evaluation in depth.

## Tool walkthrough: Langfuse tracing

In production you want every run stored as a trace you can search, open and compare. That is the job of an LLM observability tool. Langfuse is one option, open source and available hosted or self-hosted; LangSmith and Arize Phoenix are alternatives, and most such tools accept OpenTelemetry data.

What it replaces from this chapter: the `Trace` and `Span` classes, the timeline printout, and the percentile and cost tables, which become dashboards. What it adds: storage, a UI that shows a run as a tree of nested observations with inputs and outputs, filtering by user or session, and cost computed from model price definitions if you do not send your own. It does not replace the fixed ticket set or the decision about what counts as resolved.

The code follows the Langfuse Python SDK documentation (`langfuse.com/docs/observability/sdk/python/instrumentation`, plus the pages on setup, observation types and token and cost tracking), checked on 1 December 2026, against SDK version 5.3.0. The file is `ch14/langfuse_trace.py`. It was run for this book without credentials, in which case the SDK disables itself and the calls do nothing; no trace was sent to a Langfuse server, so the UI described above is from the documentation.

The client reads `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY` and `LANGFUSE_BASE_URL` from the environment. A model call becomes an observation of type `generation`, with usage and cost attached:

```python
langfuse = get_client()

with langfuse.start_as_current_observation(
    as_type="generation", name="helpline-turn", model=self.model, input={"messages": len(messages)},
) as generation:
    reply = self.inner.chat(messages, system=system, tools=tools, max_tokens=max_tokens)
    price = PRICES[self.model]
    generation.update(
        output=reply.text or [tc.name for tc in reply.tool_calls],
        usage_details={"input": reply.input_tokens, "output": reply.output_tokens},
        cost_details={"input": reply.input_tokens * price.input / 1e6, "output": reply.output_tokens * price.output / 1e6},
    )
```

A tool call is the same with `as_type="tool"`. The whole run is wrapped in a root observation, and anything started inside it becomes its child, which is what produces the tree:

```python
with langfuse.start_as_current_observation(as_type="agent", name="helpline-ticket", input=ticket.text) as root:
    with propagate_attributes(user_id="omar@example.com", session_id="ticket-48213"):
        run = run_agent(model, traced_tools(world.tools()), ticket.text, system=system_prompt(FINAL))
    root.update(output=run.final, metadata={"config": FINAL.name, "stop_reason": run.stop_reason})
langfuse.flush()
```

Span durations come from the real clock, so with the scripted model they would be milliseconds; the simulated durations of this chapter are not sent. The wrappers have the same shape as `MeteredModel` and `metered_tools`, which is the point: instrument at the two places the loop touches the outside world and the loop itself stays unchanged. Decide early what you put in `input` and `output`, because traces contain customer data and are subject to the same retention and access rules as your database.

## Common mistakes

- **Optimising without a quality measure.** Every lever here except caching and streaming can change answers. Without the resolved column, router v1 and "effort low" would both have shipped.
- **Reporting the average latency.** The mean hides the tail. Report p50 and p95, and look at the slowest traces individually.
- **Reporting cost per call or per ticket.** A cheaper call that fails, or that needs two more steps, is not cheaper. Use cost per resolved task.
- **Making tools faster when model calls are 94% of the time.** Read the breakdown before choosing what to fix.
- **Trimming or switching models first because it is easy.** Removing redundant steps is usually larger and safer.
- **Assuming the parallel tool calls ran in parallel.** Check the trace: the tool spans of one turn should overlap.
- **Breaking the cache without noticing.** A timestamp in the system prompt or a reordered tool list changes the prefix, and every call becomes a cache miss. Watch the cached-token count.
- **A budget in the prompt.** Limits belong in the loop, with a defined action when they are hit.
- **Treating streaming as a speed-up.** It improves the wait, not the total. Background jobs gain nothing from it.

## Summary

Measure latency, cost and quality together, on a fixed set of tasks, before and after every change. An agent's time is mostly model calls, and within them mostly output and reasoning tokens, multiplied by the number of sequential steps. Its money is mostly input tokens re-sent on every step. Read a trace to find redundant steps, bloated inputs and long outputs. Apply levers in roughly this order: remove steps, run independent tool calls together, trim context, shorten output, turn reasoning effort down where it holds, route easy tasks to a small model, cache the prefix, and stream early text. Keep batch for work nobody waits on. Protect the system with per-task budgets enforced in code, and state targets as thresholds on p95 latency, time to first text and cost per resolved task, with quality as a floor, checked automatically.

## Terms introduced

- **latency**: the time from a request to its complete answer.
- **time to first token**: the time from sending a request until the first token of output arrives.
- **p95**: the value that 95% of measurements are at or below; the usual way to state a latency target.
- **cost per task**: total spend divided by the number of tasks completed correctly.
- **model routing**: choosing which model handles a request, based on a cheap first judgement of how hard the request is.
- **reasoning effort dial**: the reasoning-effort setting treated as a tunable trade of accuracy against time and output tokens, set per kind of task by measurement.
- **trace**: the record of one run as a set of timed spans.
- **span**: one timed unit of work inside a trace, such as a model call or a tool call, with its tokens and cost.
- **budget**: a hard limit on the money, time or steps one task may use, enforced by the loop.

## Interview questions

**1. An agent takes 40 seconds per task. How do you find out why?**
Record a trace for a sample of runs: a span per model call and tool call with start, duration and tokens. Split total time into model and tool time, then look at individual traces for the shape: how many sequential model calls, how large each input is, how many output and reasoning tokens each call writes, and whether any tool is slow. Look at the p95 runs separately, because their cause is often different from the median's.

**2. Why do input tokens usually dominate an agent's cost when output tokens are several times more expensive each?**
Because the API is stateless: every step re-sends the system prompt, tool descriptions and full history, while each step's output is a short tool call. Ten steps with a 4,000-token prefix is 40,000 input tokens before any history, against a few hundred output tokens. That is also why prompt caching and trimming the prefix pay off most in agents.

**3. You are asked to halve cost. Which levers do you try, and in what order?**
First the ones with little quality risk: remove redundant steps, trim the system prompt and tool results, enable prompt caching, cap output length. Then the trade-offs: lower reasoning effort, route simple requests to a smaller model. After each one, re-run the eval set and compare cost per resolved task and the resolution rate; drop any lever that lowers quality below the floor.

**4. What is model routing, and how does it go wrong?**
A cheap classifier decides per request whether a small model can handle it. It goes wrong when the classifier sends a hard request to the small model, which then fails in a way that may be costly, such as a wrong refund. Mitigations: bias the router towards the large model, evaluate the router on its own labelled set, keep misrouted cases in the eval, and let the small model escalate when unsure.

**5. Does streaming make an agent faster?**
No. Total time is the same; streaming shows output as it is generated, so the user waits less before seeing something. In an agent the final answer comes after the tool steps, so you also need early visible output: a short status line or progress events. The metric is time to first visible text for the whole run, not the last call's time to first token.

**6. Why state a latency target as p95 and not as an average?**
An average can be met while one user in ten waits a minute. Percentiles describe what the slow users experience, and the tail often has its own causes, such as a slow dependency or the hardest task type. State the percentile, the threshold and the traffic it is measured on.

**7. How do you stop one run from costing a hundred times the normal amount?**
Per-task budgets enforced in the loop: a step limit, a cost limit and a wall-clock limit, checked before each model call, with a defined action at the limit such as escalating to a human. Set them above normal runs so they only catch runaways, add timeouts on tools, and keep an account-level spending alert.

**8. When would you use a batch API in an agent system?**
For work with no user waiting and one call per item: nightly summaries, backlog classification, eval runs, offline grading. It costs about half and returns within hours. It suits interactive or multi-step runs badly, because each step would wait for a batch to complete.

## Exercises

Solutions are in `code/ch14/solutions/`.

1. **Cost by hand.** A run makes five model calls. The prefix is 3,000 tokens, each turn adds 400 tokens of history, and each call writes 150 output tokens. Using the price table, compute the cost with and without prompt caching, call by call. Which call is more expensive with caching? (`ex1_cost_by_hand.py`)
2. **What is in the tail.** For the final configuration, list the five slowest runs and the slowest span in each. What are the two causes of the tail, and which of this chapter's levers addresses neither? (`ex2_tail.py`)
3. **A budget that is too tight.** Run the final configuration with a per-ticket time budget of 20, 10 and 5 seconds, using `run_with_budget`. Report the resolution rate and p95 for each. Why can a run still exceed its budget? (`ex3_budget_on_mix.py`)
4. **Targets in CI.** Turn the four targets into a pytest file with one test per target, so that a failing target names itself in the test report. (`test_ex4_targets.py`)
