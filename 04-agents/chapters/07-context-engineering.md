# Chapter 7: Context engineering for agents

## What you will learn

- Why the context window is both the agent's only view of the world and a budget you spend on every step.
- How to measure what a long run sends to the model, step by step, and see what the tokens are made of.
- Four ways to keep the window small: lean tool results, clearing old results, compaction, and loading things only when they are needed.
- What a summary of older turns must preserve, and how an agent uses files as memory outside the window.
- How prompt caching works in a loop, what breaks it, and how to do the cost arithmetic.
- How the Anthropic API offers caching, tool-result clearing and compaction as request options.

Chapter 2 built the agent loop: call the model, run the tools it asks for, append the results, call again. Chapter 6 covered what the agent remembers between sessions. This chapter is about the thing in between: what is in the request on step 30 of a 40-step run, how it got there, and what it costs.

A reminder of two terms from chapter 1. A token is the unit a model reads and is billed in, roughly four characters of English text. The context window is everything the model receives in one call: the system prompt, the tool definitions and the whole conversation so far, up to a fixed maximum.

All code is in `code/ch07/`. The agent is Buildr, the company whose product edits web apps from chat instructions.

## The window is all the agent has, and you pay for it every step

The model has no access to the project, the user or its own earlier calls. On each step it sees one request and nothing else. If a fact is not in that request, the model does not know it. If a fact is there but buried under 40,000 tokens of test logs, the model may not use it.

**Context engineering** is deciding what goes into each request: what to include, in what form, what to drop, and what to keep somewhere else until it is needed. Prompt writing is one part of it. In an agent most of the request is not written by you at all. It is tool output, and it accumulates.

Chapter 2 showed that the API is stateless, so the loop resends the conversation on every call. That makes the cost of a run the sum of every request, not the size of the last one. If each step adds about 1,000 tokens, step 1 sends 1,000, step 2 sends 2,000 and step 40 sends 40,000. The total is 820,000 tokens for a conversation that ends at 40,000. Input cost grows with the square of the number of steps.

So treat the window as a **context budget**: a number of tokens you decide to spend per request, well below the model's maximum. Current large models accept hundreds of thousands of tokens or more. That limit is rarely the one that matters. Cost, speed and quality all get worse long before the window is full.

## Case: Buildr's 40-step run

Buildr is asked to change a studio-bookings app: 34 files, about 2,600 lines, with routes, templates, a stylesheet, tests and four documents of team conventions. The request from the user:

```text
Add promo codes to checkout. A code such as WELCOME10 takes 10% off the subtotal, before tax.
Show a promo code field on the checkout page and the discount on the receipt. One rule from
finance: round the discount down to whole cents and never use float arithmetic on money.
Keep the signature of pricing.total() as it is.
```

The first version of Buildr has four tools, `read_file`, `search`, `edit_file` and `run_tests`, and was built the way first versions usually are. `read_file` returns the whole file. `search` returns every match with three lines of context either side. `edit_file` returns the whole updated file as confirmation. `run_tests` returns the full log. The four convention documents are pasted into the system prompt so the agent "always has them".

The team's complaint is in three parts: long runs get slow, they get expensive, and now and then the agent ignores something it was told at the start. Before changing anything, measure. `ch07/loop.py` is the loop from chapter 2 with one addition: it records the tokens sent on every model call.

```text
$ python -m ch07.measure_baseline
project: 2,603 lines; run: 40 tool calls, 41 model calls

model call   tokens sent   sent so far
         1         2,530         2,530
         5         5,599        23,352
        10         8,981        63,156
        15        15,384       128,054
        20        21,137       218,173
        25        28,343       342,980
        30        37,621       508,520
        35        41,996       703,352
        40        46,820       930,214
        41        50,275       980,489

what the last request (50,275 tokens) is made of:
   23,543   47%  results of run_tests
   11,069   22%  results of read_file
    7,049   14%  results of search
    5,147   10%  results of edit_file
    2,212    4%  system prompt (with the four documents)
      909    2%  the model's own tool calls
      237    0%  tool definitions
       80    0%  the user's task

tests at the end: 58 passed, 0 failed
finance rule (no float arithmetic on money): BROKEN
final answer: Promo codes are in: a field on the checkout page, the discount applied as a percentage before tax, a line on the receipt, and tests for both.
```

The agent here is scripted: it makes the same 40 tool calls on every run, so the numbers are repeatable. Token counts are the scripted model's estimate of four characters per token. All figures in this chapter are illustrations from that script. A live model (`AIBOOK_LIVE=1`) would choose its own steps and your numbers would differ, but the shape would not.

Three things to read from the output.

**The total is 20 times the final size.** The last request is 50,000 tokens. The run sent 980,000. Almost all of that is the same text sent again and again.

**93% of the window is tool output.** The user's task is 80 tokens. The model's own decisions are 909. Nearly half the window is test logs, and the suite was run seven times: seven copies of 58 test names with debug logging, of which the agent needed two failure messages.

**The tests pass and the task is wrong.** At step 32 the agent wrote `round(subtotal_cents * (1 - percent / 100))`, which is float arithmetic and rounds to the nearest cent, and then wrote a test that agrees with its own code. For a $19.99 class with 10% off it charges $17.99 where finance expects $18.00. The rule was in the first message. By step 32 that message was 80 tokens under 38,000 tokens of logs and file dumps.

### Why long runs degrade

Models use information less reliably as the window fills. An instruction that is followed when it sits in a 2,000-token request can be missed in a 40,000-token one, and the more unrelated text surrounds it, the more likely that is. This is usually called **context rot**. Three things feed it in an agent:

- **Irrelevant tool output.** Passing tests, a 698-line stylesheet read to change one rule, search hits in files that do not matter.
- **Repeated history.** The same file read three times, the same log seven times. Each copy also competes with the others: an old copy of a file the agent has since edited is now wrong.
- **Lost instructions.** The task and its constraints are a shrinking fraction of the window and sit furthest from where the model is writing.

The scripted Buildr models this crudely. Just before step 32 it checks the request it was sent. It follows the finance rule only if the rule's words are present and the request is under 20,000 tokens. A real model has no such cliff; its error rate rises gradually and varies between models. The cliff is there so that the output is the same every time you run it.

Slowness has the same cause. Time for a model call rises with the number of input tokens it must process, and the run makes 41 calls.

## What belongs in the window

Before fixing anything, sort the contents by how long each is needed.

| Content | Needed for | Where it should live |
| --- | --- | --- |
| The task and its constraints | The whole run | In the window, always, verbatim |
| Current plan and progress | The whole run, changing | In the window, short; or a notes file re-read when needed |
| Result of the latest tool calls | The next step or two | In the window |
| Results of old tool calls | Rarely | Outside: the file is on disk, the log is in a file, the search can be rerun |
| Reference documents | Only when the task touches them | Outside, with a one-line pointer in the window |
| Full logs, big payloads | Almost never in full | Outside, with a summary and a path in the window |

The principle: the window holds what the model needs to decide the next step, and a way to get everything else. The four fixes below apply it from the cheapest to the most invasive.

## Fix 1: keep tool results small at the source

The best place to cut a tool result is inside the tool, before the result ever enters the conversation. Chapter 3 covered output design for tools; here is what it means for these four. `BuildrWorld(lean=True)` gives the same tools with different return values.

**Truncate with a way to continue.** `read_file` returns at most 60 lines and says how to get more:

```python
chunk = lines[start_line - 1 : start_line - 1 + MAX_LINES]
text = "\n".join(chunk)
end = start_line - 1 + len(chunk)
if end < len(lines):
    text += f"\n[lines {start_line}-{end} of {len(lines)}; call read_file with start_line={end + 1} for more]"
```

The note matters as much as the cut. A silently truncated result looks like a complete one, and the model will reason from it as if it were.

**Return locations, not surroundings.** `search` returns `path:line: text` for the first 12 matches and a count of the rest.

**Confirm, do not echo.** `edit_file` returns `ok: app/pricing.py updated (+7 lines)`. The model wrote the edit; it does not need the file back.

**Summarise, and return a reference to the full output.** `run_tests` writes the full log to a file in the project and returns the count, the failures and the path:

```python
(self.root / ".buildr/test.log").write_text(log)
lines = log.splitlines()
keep = [lines[-1]] if lines else ["no output"]
for i, line in enumerate(lines):
    if line.lstrip().startswith("FAILED"):
        name = next((lines[j] for j in range(i, -1, -1) if lines[j].startswith("tests/")), "")
        keep += [name, *lines[i : i + 2]]
return "\n".join(keep) + "\n[full log: .buildr/test.log]"
```

A passing run is now `58 passed, 0 failed` and the path of the log, where it was 3,300 tokens. A failing run is this:

```text
54 passed, 2 failed
tests/test_checkout.py::test_checkout_returns_total_in_cents
  FAILED AttributeError: module 'app.pricing' has no attribute 'apply_promo'
    at app/routes/checkout.py:33 in checkout: discounted = pricing.apply_promo(pricing.subtotal(payload["lines"]), payload.get("promo_code"))
[full log: .buildr/test.log]
```

That last line is the pattern of returning a reference, not a blob. Nothing is lost. If the agent wants the debug output for one test it can search the log file with the tools it already has. The same pattern applies to any large payload: an API response saved to a file and described in two lines, a query result stored with its row count and first rows shown.

The result of this one change, from the table later in the chapter: the largest request drops from 50,275 tokens to 10,337, the run's input from 980,489 to 288,307, and the agent keeps the finance rule.

## Fix 2: clear old tool results

Lean results still accumulate. A file the agent read at step 3 is still in the window at step 40, although the agent has since edited that file and the copy is out of date.

**Tool-result clearing** replaces the content of old tool results with a short placeholder, keeping the most recent few. The tool calls stay, so the model can still see what it did and in what order; only the bulky output goes.

```python
def clear_old_results(messages: Sequence[Message], keep: int = 5) -> list[Message]:
    """Keep the last `keep` tool results; blank the rest. Calls stay visible."""
    ids = [m["tool_call_id"] for m in messages if m["role"] == "tool"]
    return _blank(messages, set(ids[:-keep]))
```

Each cleared result becomes `[read_file result cleared to save context; call the tool again if you need it]`. This is safe for tools whose output can be fetched again. It is not safe for a result that exists nowhere else, such as the answer a user typed or the output of a one-off action; exclude those tools from clearing, or save their results to a file first.

The loop applies the function as a *view*: the full history is kept, and the cleared copy is what gets sent.

```python
sent = view(run.messages) if view else run.messages
reply = model.chat(sent, system=system, tools=specs)
```

There are two ways to schedule it. Clearing on every call keeps the window smallest. Clearing in batches does nothing until the messages pass a threshold, then clears everything except the last few in one go. The second sends more tokens and, as the caching section shows, costs less than half as much. Remember that there is a choice.

## Fix 3: compaction

Clearing removes tool output but keeps every turn. In a run of several hundred steps the turns themselves add up. **Compaction** replaces the older part of the conversation with a summary written by a model, and continues from the summary plus the most recent turns.

```python
def __call__(self, messages: list[Message]) -> list[Message]:
    if count_tokens(messages) <= self.trigger_tokens:
        return messages
    cut = len(messages) - self.keep_recent
    while cut > 0 and messages[cut]["role"] != "assistant":
        cut -= 1  # never separate a tool result from the call that asked for it
    if cut < 2:
        return messages
    old, recent = messages[:cut], messages[cut:]
    self.compactions += 1
    reply = self.summariser.complete(f"{self.instructions}\n\n<transcript>\n{transcript(old)}\n</transcript>")
    ...
    return [user(summary), *recent]
```

Two details in that code are easy to get wrong. The cut must fall on a turn boundary: chapter 2's rule that every tool call has a result still holds, and a request that starts with an orphaned tool result is rejected by provider APIs. And the summary is itself a model call that reads everything it summarises, so compaction is billed. The two compactions in the run below cost about 6,400 input tokens between them.

### What must survive

Compaction is lossy by design, so the question is what you cannot afford to lose. The first attempt uses the obvious instruction, "Summarise the conversation so far in a short paragraph." Here is what the agent continued from:

```text
[Summary of the work so far; the earlier messages were removed]
The user asked: Add promo codes to checkout. So far the agent has explored the codebase, edited 0 file(s) and run the tests (56 passed, 0 failed).
```

It is a fair summary of the conversation. It also deleted the finance rule and the instruction about `pricing.total()`, because the summary replaced the first message along with everything else. The window is now tiny and the agent breaks the rule anyway. Before, the instruction was hard to find; now it is gone.

A compaction prompt should name what to keep:

```python
STRUCTURED_INSTRUCTIONS = """You are compacting an agent's working history. The agent will continue from your summary and will not see the original. Write these sections:
## Task: what the user asked for, in their words.
## Constraints: every rule or limit the user gave, copied verbatim.
## Files changed: each file edited so far.
## State: the result of the latest test run and anything known to be broken.
## Next: what remains to be done.
Leave out file contents and tool output; they can be read again."""
```

```text
[Summary of the work so far; the earlier messages were removed]
## Task
Add promo codes to checkout. A code such as WELCOME10 takes 10% off the subtotal, before tax. Show a promo code field on the checkout page and the discount on the receipt. One rule from finance: round the discount down to whole cents and never use float arithmetic on money. Keep the signature of pricing.total() as it is.
## Constraints
- One rule from finance: round the discount down to whole cents and never use float arithmetic on money.
- Keep the signature of pricing.total() as it is.
## Files changed
none
## State
Latest test run: 56 passed, 0 failed.
## Next
Continue from the recent messages below; finish what the task lists and has not been done.
The removed messages are saved in .buildr/transcript-1.jsonl; search it if you need a detail.
```

The list to preserve is the same for most agents: the task in the user's words, constraints verbatim, decisions made and why, what has been changed in the world, the current state, and the next steps. Paraphrase is the risk. "Round down, no floats" survives being copied and does not survive "handle rounding appropriately". An alternative that needs no trust in the summariser is to pin the first user message and never compact it; exercise 2 does this.

The summariser in this chapter is scripted too: it writes a short progress paragraph when asked for one and copies constraints when told to. Real summarisers behave in the same direction, but not perfectly, which is why the prompt should be tested on real transcripts.

### Files as external memory

The last line of the summary points at a file. Before discarding the old messages, the compactor wrote them to `.buildr/transcript-1.jsonl` in the project. The agent can search it with the tools it has. The test log from fix 1 is the same idea.

A file system is the cheapest memory an agent can have: unlimited in size, free until read, and readable in slices. Coding agents use it constantly: a notes or to-do file updated as work proceeds and re-read after each compaction, large outputs saved and referenced by path, intermediate results written down so that they need not be held in the window. Chapter 6's scratchpad was this idea inside one process; here it is on disk, where it also survives a restart.

## Fix 4: load just in time

The four convention documents cost 2,076 tokens on every one of 41 calls, about 85,000 tokens over the run. The task touched one of them.

**Just-in-time context** means giving the agent a pointer instead of the content, and letting it fetch the content when the task calls for it. The system prompt now carries an index:

```text
Project documents (read one with read_file when the task touches its subject):
- docs/CONVENTIONS.md: money, handlers, naming, what must not change
- docs/API.md: every endpoint and its required fields
- docs/DEPLOY.md: release steps, environment variables, rollbacks
- docs/STYLE.md: front-end layout, colours, components, class names
```

The system prompt shrinks from 2,212 tokens to 136. The agent reads `CONVENTIONS.md` at step 2 because the task involves money, and never loads the deployment guide.

The codebase itself was already handled this way: nobody pasted 2,600 lines into the prompt; the agent searches and reads. The same reasoning covers three other things you will meet:

- **Instruction files.** Many coding agents load a project file of standing instructions (often named `AGENTS.md` or after the tool) into every session. Keep it to what is needed on most tasks, and have it point to longer documents.
- **Skills.** A skill is a folder containing an instructions file and any scripts or reference material for one kind of task, such as "produce a release note" or "fill in the tax form". Only each skill's name and one-line description sit in the window; the agent reads the full instructions when a task matches. Fifty skills cost fifty lines.
- **Tool definitions.** Chapter 3's tool search does the same for large tool sets.

The trade-off is real. On-demand loading costs a step, and the agent must realise it needs the document. A rule that applies to every task ("money is integer cents") belongs in the always-loaded prompt; a rule for one kind of task belongs behind a pointer whose description makes the need obvious. If the index line for `CONVENTIONS.md` did not mention money, the agent would have had no reason to open it.

## Sub-agents keep exploration out of the main window

Some work is mostly reading: find every place a function is called, work out how authentication flows through twelve files. The reading is bulky, and the conclusion is two sentences. A **sub-agent** is a second agent loop with its own empty window, given a brief by the main agent; it does the reading and returns only the conclusion. The main window gains two sentences, not twelve files.

It is the strongest form of context isolation and it has costs: the sub-agent starts knowing nothing, the brief has to carry what it needs, and the total tokens across both agents usually go up. Chapter 11 covers the design properly. For this chapter, note it as the option for exploration-heavy steps.

## The fixes, measured

```text
$ python -m ch07.fixes
configuration                          largest request  input tokens, whole run  vs first  finance rule  tests
0 first version                                 50,275                  980,489      100%  BROKEN        58 passed, 0 failed
1 lean tool results                             10,337                  288,307       29%  kept          58 passed, 0 failed
2 + clear old results, every call                4,841                  163,926       17%  kept          58 passed, 0 failed
3 + clear old results, in batches                5,943                  196,996       20%  kept          58 passed, 0 failed
4 + compaction, short summary                    5,825                  183,074       19%  BROKEN        58 passed, 0 failed
5 + compaction, structured summary               5,809                  185,853       19%  kept          58 passed, 0 failed
6 = 5 + documents on demand                      3,835                  102,162       10%  kept          58 passed, 0 failed
```

Configurations 2 to 5 each add one thing to configuration 1; the totals for 4 to 6 include the tokens spent on summaries. Three conclusions.

Lean tool results did most of the work: 71% of the input gone with no change to the loop. Start there. In this short run clearing and compaction take the remainder down by about a third; their share grows with run length, because they stop growth where lean results only slow it.

The tests column is identical in every row, including the two where the task was done wrong. A context change can break behaviour without breaking tests, so judge these changes with evals that check the task (Book 5), not with the suite alone.

Row 2 sends the fewest tokens of the single fixes. The next section shows it is not the cheapest.

## Prompt caching in a loop

Every request in the baseline run repeated the previous request and added a little. Providers let you avoid paying full price for the repeated part.

### How prefix caching works

When a model reads a prompt it computes internal state for each token, and the state at a position depends only on the tokens before it. **Prompt caching** stores that state for the start of a request so that a later request beginning with exactly the same tokens can skip the computation. The stored start is the **cache prefix**. A request that finds its prefix stored gets a **cache hit** and pays a reduced price for those tokens. Storing a prefix is a **cache write** and costs a little more than normal input.

The rules, as documented by Anthropic for the Claude API (checked 1 December 2026; OpenAI and Google offer prompt caching with different mechanics and prices):

- You mark where a cacheable prefix ends with a breakpoint. The prefix is everything up to it, in the order the API assembles the request: tool definitions, then system prompt, then messages.
- Matching is exact. One changed character at position N means nothing from N onwards is read from the cache.
- An entry lasts 5 minutes, or 1 hour if you ask for it. Each read renews the timer.
- A cache write with the 5-minute lifetime costs 1.25 times the base input price; with the 1-hour lifetime, 2 times. A cache read costs 0.1 times the base price as the general rule, with some models lower: on Claude Opus 5.5, at $4 per million input tokens, reads are 0.05 times, $0.20 per million.
- Prefixes below a minimum length are not cached (512 tokens on that model; higher on some others), and there are at most four breakpoints per request.

An agent loop is the best case for this. Request 21 is request 20 plus one assistant turn and one tool result. If the history is only ever appended to, every request's prefix is the whole of the previous request.

### The arithmetic

Take the baseline run. Without caching, 980,000 input tokens at $4 per million is $3.92.

With caching, each token is written once, when it first appears, and read on every later request. The conversation ends at about 50,000 tokens, so writes total about 50,000 tokens: 50,000 × 1.25 × $4 per million = $0.25. The remaining 930,000 are reads: 930,000 × 0.05 × $4 per million = $0.19. Total about $0.44, a ninth of the uncached cost. Caching turns the quadratic cost of resending into something close to linear.

Break-even is quick. A prefix sent twice costs 2.0 units uncached and 1.25 + 0.05 = 1.30 cached. Caching loses only when a prefix is written and never read again.

`ch07/caching.py` simulates the accounting so you can check a design offline. It does not model the model, only the bookkeeping: a request is a list of text blocks, and the cache is a table of prefix hashes with expiry times.

```python
hit = -1  # index of the last block served from the cache
for mark in reversed(marks):
    window = range(mark, max(mark - self.lookback, -1), -1)
    hit = next((i for i in window if self.entries.get(prefix_hash[i], -1.0) > now), -1)
    if hit >= 0:
        break
usage = Usage(read=sum(tokens[: hit + 1]), write=sum(tokens[hit + 1 : marks[-1] + 1]), uncached=sum(tokens[marks[-1] + 1 :]))
```

Each request has two breakpoints: one after the system prompt and one on the last message. From each, the lookup walks back at most 20 blocks looking for a stored prefix, which is the documented lookback limit (the real API counts content blocks slightly differently from this model's one block per message). The three numbers in `Usage` correspond to the three fields the API reports: `cache_read_input_tokens`, `cache_creation_input_tokens` and `input_tokens`.

```text
$ python -m ch07.cache_demo
Configuration 1, request by request (tokens):
request    total   cache read   cache write   full price
      1    2,529            0         2,529            0
      2    2,747        2,529           218            0
      3    2,860        2,747           113            0
      4    3,217        2,860           357            0
      5    3,464        3,217           247            0
     41   10,310       10,295            15            0

Input cost of the whole run at $4 per million tokens (write 1.25x, read 0.05x):
configuration                                 tokens   read   no cache    cached   ratio
0 first version                              979,904    95%   $ 3.920   $ 0.437     11%
1 lean tool results                          287,731    96%   $ 1.151   $ 0.107      9%
2 + clear old results, every call            163,324    75%   $ 0.653   $ 0.226     35%
3 + clear old results, in batches            196,405    94%   $ 0.786   $ 0.100     13%
5 + compaction, structured summary           179,194    94%   $ 0.717   $ 0.091     13%
```

The first table is what a healthy loop looks like: each request reads everything the previous one sent and writes only what was added. When you turn caching on in production, this is the pattern to look for in the usage fields. (Output tokens are billed separately and are unaffected. Row 5 leaves out the two summary calls, about $0.03.)

The second table answers the question left open earlier. Clearing on every call (row 2) sends the fewest tokens and costs more than twice as much as rows 1, 3 and 5. Each call blanks one more old result, which changes a message in the middle of the prefix, so everything after that message is written again at 1.25 times the price. Batch clearing (row 3) changes the prefix only a few times in the run. Row 2 is also dearer than row 1, which does no clearing at all.

This is the main tension in context engineering for agents. Editing the history saves tokens and breaks the cache from the point of the edit. Appending preserves the cache and lets the window grow. The practical answer: keep tool results small before they enter the history, which costs nothing in cache terms; leave the history append-only for long stretches; and when you do clear or compact, do it rarely and remove a lot each time.

### Keeping the prefix stable, and what breaks it

```text
The same run (configuration 1) with the prefix disturbed:
what changed                                  tokens   read   no cache    cached   ratio
nothing                                      287,731    96%   $ 1.151   $ 0.107      9%
a timestamp in the system prompt             288,100     0%   $ 1.152   $ 1.440    125%
tool list reordered once, at request 21      287,731    94%   $ 1.151   $ 0.141     12%
a 10-minute pause before request 21          287,731    94%   $ 1.151   $ 0.141     12%
```

A timestamp at the top of the system prompt changes the first tokens of every request. Nothing is ever read, every request is a full write, and the run costs 25% more than with caching off. No error is raised. The only sign is a read count of zero.

The usual causes, all of which act on the front of the request:

- **Anything that varies per request in the system prompt**: the time, a request ID, a random example. Put dates and per-turn facts in a message near the end.
- **A tool list that is not byte-identical**: built from a set or a dict with unstable order, filtered per user, or changed mid-run. Tools come first in the prefix, so this invalidates everything. Sort them, and if the agent needs a different mode, say so in a message.
- **Non-deterministic serialisation** of anything in the history, such as JSON with unordered keys.
- **Editing earlier messages**: clearing, compaction, or re-inserting a reminder at a new position each turn.
- **Switching model** mid-run. Caches are per model.
- **Time**. A pause longer than the entry's lifetime, such as waiting for a user or a slow tool, costs one full rewrite. If such gaps are common, the 1-hour lifetime can be worth its doubled write price; exercise 3 works out when.

The discipline is the same in every case: stable things first, volatile things last, history append-only.

## Tool walkthrough: Anthropic's context features

The Claude API offers all three mechanisms as request options, so you can use them without writing `caching.py` or `context.py` yourself. The code below is in `ch07/anthropic_context.py`. It was written from Anthropic's documentation, checked on 1 December 2026: [prompt caching](https://platform.claude.com/docs/en/build-with-claude/prompt-caching), [context editing](https://platform.claude.com/docs/en/build-with-claude/context-editing) and [compaction](https://platform.claude.com/docs/en/build-with-claude/compaction-threshold). It was not sent to the API for this book. Running the module only checks that the arguments are accepted by the method signature of the installed SDK (`anthropic` 2.20.0).

**Prompt caching** needs two markers: a fixed one on the system prompt, which also covers the tool definitions before it, and the automatic one that the API moves to the last block as the conversation grows.

```python
def cached_request(system: str, tools: list[dict], messages: list[dict]) -> dict[str, Any]:
    return {
        "model": MODEL,
        "max_tokens": 16000,
        "system": [{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
        "tools": tools,
        "messages": messages,
        "cache_control": {"type": "ephemeral"},
    }
```

`{"type": "ephemeral"}` is the 5-minute lifetime; add `"ttl": "1h"` for the longer one. After each response, read `response.usage.cache_read_input_tokens` and `cache_creation_input_tokens`. Compare them with the first table from `cache_demo`: if reads are zero on the second request, diff two consecutive request bodies to find what changed (exercise 4).

**Context editing** is fix 2 run by the server. It is a beta feature, so it uses `client.beta.messages.create` and a beta flag:

```python
"betas": ["context-management-2025-06-27"],
"context_management": {
    "edits": [
        {
            "type": "clear_tool_uses_20250919",
            "trigger": {"type": "input_tokens", "value": 30000},
            "keep": {"type": "tool_uses", "value": 5},
            "clear_at_least": {"type": "input_tokens", "value": 10000},
        }
    ]
},
```

This is `BatchClearer`: nothing happens below `trigger`, then old tool results are replaced with placeholder text, keeping the most recent `keep`. `clear_at_least` skips a clear that would remove too little to be worth the cache rewrite. The documented defaults are a trigger of 100,000 input tokens and 3 tool uses kept, and `exclude_tools` protects tools whose results must stay. Clearing is applied on the server before the model reads the request; your own message list is unchanged, and you keep sending it in full. The response's `context_management.applied_edits` says what was cleared. The documentation is explicit that each clear invalidates the cached prefix, which is the trade-off measured above.

**Compaction** is fix 3 run by the server, under its own beta flag:

```python
"betas": ["compact-2026-01-12"],
"context_management": {
    "edits": [
        {
            "type": "compact_20260112",
            "trigger": {"type": "input_tokens", "value": 100000},
            "instructions": COMPACTION_INSTRUCTIONS,
        }
    ]
},
```

When input passes the trigger (default 150,000 tokens, minimum 50,000), the API writes a summary and returns it as a `compaction` block at the start of the response content. You must append the whole `response.content` to your messages, not only its text: on the next request the API ignores everything before the latest compaction block. `instructions` replaces the default summarisation prompt entirely, so it has to ask for everything you need kept, as `STRUCTURED_INSTRUCTIONS` did. The summary call is billed and is reported under `usage.iterations`. The documentation also describes a newer on-demand form in which your code decides when to compact; this walkthrough covers the threshold form only. Whether the clearing and compaction edits can be combined in one request was not verified for this book, so the code keeps them as separate requests.

One reason to prefer the server-side forms on current Claude models: when responses include the model's thinking blocks, rewriting earlier messages yourself can make later requests fail validation, while the server-side edits are not treated as edits to your history. Check the documentation for the model you use before clearing client-side.

What the API replaces is `context.py` and the cache itself. It does not replace fix 1 or fix 4. No server feature can know that your test tool should return failures only. Alternatives: OpenAI and Gemini both cache prompt prefixes, with their own rules, and frameworks such as LangGraph provide message-trimming and summarisation helpers that run in your process.

## Common mistakes

- **Measuring the final context, not the total.** The bill is the sum over every request. Log input tokens per call.
- **Returning everything from a tool "to be safe".** The cost is paid on every later step. Return what the next decision needs and a way to get the rest.
- **Truncating silently.** A cut result without a note reads as a complete one.
- **Dropping the oldest messages to fit.** The oldest message is the task. A sliding window removes the instructions first.
- **Summarising with a generic prompt.** Constraints get paraphrased or lost. Name what must survive and copy rules verbatim.
- **Cutting between a tool call and its result.** The next request is invalid.
- **Clearing or compacting on every step with caching on.** Fewer tokens, higher bill.
- **A timestamp or ID at the top of the system prompt.** Caching silently stops working.
- **Treating caching as set up once.** A later change to prompt assembly can break it with no error. Monitor the read share.
- **Loading every document "so the agent has it".** If only some tasks need it, put a pointer in the prompt.
- **Validating a context change with the test suite only.** Tests passed in the runs that broke the rule.

## Summary

The window is the agent's entire view of the task and it is resent on every step, so a run's input cost is the sum of all its requests and grows roughly with the square of its length. Buildr's first version sent 980,000 tokens over 40 steps, 93% of its final window was tool output, and it lost a constraint given in the first message. Keeping tool results small at the source removed 71% of the tokens and restored the constraint. Clearing old results and compaction stop growth in longer runs; compaction must be told what to preserve, and files hold what is removed. Loading documents on demand took the system prompt from 2,212 tokens to 136. Prompt caching then makes the repeated prefix cheap, down to roughly a tenth of the input cost here, as long as the prefix is stable: fixed tools and system prompt first, append-only history, edits rare and large. Editing history and caching pull against each other, and the simulator in `caching.py` lets you price a design before you run it.

## Terms introduced

- **context engineering**: deciding what goes into each model request, in what form, and what is kept outside it until needed.
- **context budget**: the number of tokens you choose to spend per request, set well below the model's maximum.
- **context rot**: the decline in how reliably a model uses information as its context window fills with more, and less relevant, text.
- **compaction**: replacing the older part of a conversation with a model-written summary and continuing from the summary plus recent turns.
- **tool-result clearing**: replacing the content of old tool results with a placeholder while keeping the tool calls themselves.
- **just-in-time context**: giving the agent a pointer to information and letting it load the content only when the task needs it.
- **prompt caching**: a provider feature that stores the processed state of the start of a request so later requests with the same start pay less for it.
- **cache prefix**: the exact sequence of tokens from the start of a request up to a cache breakpoint.
- **cache hit**: a request whose prefix is found in the cache, so those tokens are billed at the reduced read price.
- **cache write**: storing a new prefix in the cache, billed at a premium over the normal input price.

## Interview questions

**1. An agent's cost per task has tripled since launch although tasks have not changed. How do you investigate?**
Log input tokens per model call and plot them by step for a few runs, then break one large request down by source: system prompt, tool definitions, results per tool. Typical findings are a tool whose output grew, a longer system prompt, or more steps per task. Also check the cache read share in the usage fields, because a change that made the prefix unstable raises cost without changing token counts.

**2. Why does input cost grow quadratically with the number of steps, and what changes that?**
The API is stateless, so step n resends everything from steps 1 to n−1. If each step adds a roughly constant amount, the total is proportional to n². Prompt caching makes the resent part cost a small fraction of the base price, which brings the bill close to linear. Clearing and compaction cap the window size, which makes the token count itself linear after the cap.

**3. Explain how prompt caching works and name three things that break it.**
The provider stores the model's processed state for an exact prefix of the request, in the order tools, system, messages, up to a breakpoint. A later request with an identical prefix reads it at a reduced price; new content is written at a premium. It breaks on any change inside the prefix: a timestamp in the system prompt, a tool list whose order or contents vary, an edit to an earlier message. It also expires after a few minutes without a read, and it does not carry across models.

**4. Tool-result clearing reduced our tokens by 40% and our bill went up. Why?**
Clearing on every step changes a message in the middle of the history each time, so everything after that point misses the cache and is rewritten at the write price. The fix is to clear in batches: do nothing until a threshold, then clear a lot at once, so the prefix changes a few times per run. Better still, make tool results small before they enter the history so less needs clearing.

**5. What must a compaction summary preserve, and how would you make sure it does?**
The task in the user's words, every constraint verbatim, decisions and their reasons, what has been changed in the outside world, the current state and the remaining steps. Write a summarisation prompt with those sections, or pin the original task message so it is never summarised. Save the removed messages to a file the agent can search. Then test it: run tasks with a constraint stated early and check after compaction that the constraint is still obeyed.

**6. When would you put information in the system prompt, and when behind a pointer the agent can follow?**
Always-loaded if nearly every task needs it and it is short: core rules, the output format, safety limits. Behind a pointer if only some tasks need it or it is long: reference documents, procedures for specific task types, large tool sets. The pointer's description must make it obvious when to load the content. The cost of on-demand loading is an extra step and the risk that the agent does not realise it should look.

**7. A coding agent's tests pass but it ignored an instruction from the first message of a long session. What are the likely causes and fixes?**
Either the instruction was still in the window but buried under tens of thousands of tokens of tool output, or it was removed by trimming or by a summary that paraphrased it. Fixes: shrink tool output so the window stays small, keep the task and constraints pinned or copied verbatim through compaction, restate key constraints near the end of the context at long intervals, and add an eval that checks the constraint, because the agent's own tests will agree with its own code.

**8. How do sub-agents help with context, and what do they cost?**
A sub-agent does a bulky piece of work, usually reading and searching, in its own window and returns only the conclusion, so the main agent's window grows by a few sentences. The costs are that the sub-agent starts with no context and depends on the brief, detail is lost in the summary it returns, total token use usually rises, and it starts a new cache prefix.

## Exercises

Solutions are in `code/ch07/solutions/`.

1. **Cap any tool.** Write a wrapper that takes any `Tool` and returns one whose results are cut to a maximum number of tokens, with a note saying what was cut. Apply it to the verbose tools with caps of 2,000, 1,000 and 500 and measure the run. Explain why it does worse than the lean tools at the same size. (`ex1_cap_any_tool.py`)
2. **Pin the task.** Write a compactor that never summarises the first user message. Show that the finance rule survives even with the short-paragraph summary, and state what this approach does not protect. (`ex2_pin_the_task.py`)
3. **Choose a cache lifetime.** Using `replay` with its `pauses` argument, compare the 5-minute lifetime (write 1.25×) with the 1-hour lifetime (write 2×) for the lean run with 0, 1, 2, 4 and 8 ten-minute pauses. At how many pauses does the 1-hour lifetime become cheaper? (`ex3_ttl_choice.py`)
4. **Find the invalidator.** Write a function that takes two consecutive requests as block lists and reports the first block and character where the second stops repeating the first, and how many cached tokens are lost. Try it on an append-only pair, a pair with a timestamp in the system prompt, and a pair produced by clearing on every call. (`ex4_find_the_invalidator.py`)
