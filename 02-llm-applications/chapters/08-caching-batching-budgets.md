# Chapter 8: Prompt caching, batching and token budgets

**What you will learn**

- What a model API charges for, and how to compute a request's cost from its usage.
- How prompt caching works: exact-prefix matching, cache writes and reads, breakpoints, and lifetime.
- What silently breaks a cache, and how to lay out a prompt so that it stays cacheable.
- The break-even arithmetic that tells you whether caching pays, and how to read cache hits from usage.
- When to move work to a batch API, and what you trade for the lower price.
- How to set token budgets per feature, user and tenant, and estimate a feature's monthly cost before building it.

An LLM feature has a running cost that most backend features do not: every request is billed by size. This chapter covers the three tools that control that bill without changing what the feature does: prompt caching, batch processing and budgets. Prompt caching gets the most space, because it gives the largest saving and fails without any error when you get it wrong.

All code is in `code/ch08/`. Run the scripts from the `code/` folder. Prices, multipliers, minimum lengths and lifetimes in this chapter are from the providers' documentation as checked on 1 December 2026, with the URL at each first use. They will change. The arithmetic and the code take prices as inputs, so the method outlives the numbers.

## What you pay for

Providers bill per token, the unit of text a model reads and writes (chapter 1). A request has two sides:

- **Input tokens** are everything you send: tool definitions, the system prompt, documents, the conversation so far and the new message.
- **Output tokens** are everything the model generates. On a reasoning model that includes the tokens it spends thinking before it answers, whether or not you see them.

Output tokens cost more than input tokens, five times more on the price list used here. But most applications send far more than they receive: a question about a long document is tens of thousands of input tokens and a few hundred output tokens. So the input side usually dominates the bill, and the input side is what caching reduces.

With caching there are three kinds of input, each at its own price: ordinary input, input written to the cache, and **cached tokens**, the input tokens the provider served from its cache instead of processing again. The response's usage object reports how many tokens fell into each kind. Cost is then a sum of products.

`ch08/pricing.py` holds a price table and that sum. The prices are Anthropic's, in US dollars per million tokens, from https://platform.claude.com/docs/en/about-claude/pricing:

```python
OPUS = Price("claude-opus-5-5", input=4.00, output=20.00,
             cache_write_5m=5.00, cache_write_1h=8.00, cache_read=0.20)

def cost(usage: Usage, price: Price, batch: bool = False) -> float:
    dollars = (
        usage.input * price.input
        + usage.cache_write_5m * price.cache_write_5m
        + usage.cache_write_1h * price.cache_write_1h
        + usage.cache_read * price.cache_read
        + usage.output * price.output
    ) / MILLION
    return dollars * (price.batch_discount if batch else 1.0)
```

Here is one request, a 30,640-token prompt with a 350-token answer, in three situations:

```text
$ python -m ch08.usage_cost
Prices for claude-opus-5-5, per million tokens, checked 1 December 2026:
  input $4.00   output $20.00   cache write (5 min) $5.00   cache write (1 h) $8.00   cache read $0.20

request                             prompt   input $  output $   total $
no caching                          30,640    0.1226    0.0070    0.1296
first request, writes the cache     30,640    0.1532    0.0070    0.1602
later request, reads the cache      30,640    0.0063    0.0070    0.0133

The same cache hit as OpenAI would report it (input_tokens includes the cached part):
  uncached input 40, cache read 30,600, output 350
```

The same prompt costs 13 cents, 16 cents or 1.3 cents depending on what the cache did. The rest of the chapter is about getting the third line.

One trap when you write this function for real: providers count differently. In Anthropic's usage, `input_tokens` is only the uncached part, and the whole prompt is `input_tokens + cache_creation_input_tokens + cache_read_input_tokens`. In OpenAI's Responses API, `input_tokens` is the whole prompt, and `input_tokens_details.cached_tokens` and `cache_write_tokens` are parts of it. Multiply the wrong field by the full price and your cost dashboard is wrong by a large factor in one direction or the other. `from_anthropic` and `from_openai` in `pricing.py` convert both into one shape.

## Prompt caching: the idea

Before a model can generate anything, it has to process the prompt, and that work is the same every time the same text arrives. **Prompt caching** means the provider stores the processed form of the beginning of a prompt and, when a later request starts with exactly the same beginning, reuses it and charges much less for those tokens.

This is not a cache of answers. The model still runs and still generates a fresh reply; only the reading of the repeated part is skipped. Caching does not change what the model outputs. (Caching whole answers is a different technique, covered near the end of the chapter.)

Four terms:

- The **cache prefix** is the part of the prompt, from its very first token up to some point, that is stored and matched.
- A **cache breakpoint** is a marker that says where a prefix ends: "everything up to here may be cached".
- A **cache write** is a request that stores a new prefix. On Anthropic's price list it costs more than ordinary input: 1.25 times the input price for the default lifetime.
- A **cache hit** (or cache read) is a request whose beginning matched a stored prefix. It is billed at a fraction of the input price: 0.1 times on most Anthropic models, and 0.05 times on Claude Opus 5.5 and Claude Sonnet 5.5.

So caching is a bet. You pay a 25% premium once and expect to earn it back through cheap reads. The bet is lost when there are no reads.

## Exact-prefix matching

The rule that governs everything else: **a cached prefix is reused only if the new request is identical to it from the first token to the breakpoint.** The match is exact. One changed character at position 10 means nothing after position 10 can be read from the cache.

The order of the prompt as the provider assembles it is tool definitions, then the system prompt, then the messages. A change to a tool definition therefore invalidates everything, and a change in the latest message invalidates nothing before it.

Two more documented rules matter in practice (Anthropic, https://platform.claude.com/docs/en/build-with-claude/prompt-caching):

- There is a **minimum cacheable length**. On Anthropic it is between 512 and 4,096 tokens depending on the model (512 on the current generation). A shorter prefix is processed normally with no error; the only sign is that the usage shows zero tokens written and read.
- Writes happen only at breakpoints. When a request arrives, the provider looks for an existing entry at each breakpoint and at up to 20 blocks before it. It finds entries that earlier requests wrote. It does not discover on its own which part of your prompt is stable.

### A simulator

A provider's cache cannot be run offline, so `ch08/cache_sim.py` implements these rules locally. A prompt is a list of blocks; a block can carry a breakpoint:

```python
@dataclass(frozen=True)
class Block:
    text: str
    tokens: int = 0   # given for a large document; otherwise estimated from the text
    cache: str = ""   # "", "5m" or "1h": a breakpoint with that lifetime
```

`PromptCache.send(at, blocks)` takes a request arriving at time `at` and returns its usage. The core is a hash of the prompt up to each block, a lookup, and a store:

```python
for bp in reversed(breakpoints):
    for pos in range(bp, max(bp - LOOKBACK, -1), -1):
        expires, ttl = self.entries.get(keys[pos], (0.0, ""))
        if expires > at:
            self.entries[keys[pos]] = (at + TTL_SECONDS[ttl], ttl)  # a read refreshes the entry
            read_upto = pos
            break
```

Everything up to the matched position is read; every breakpoint beyond it writes a new entry; whatever follows the last breakpoint is ordinary input. The simulator is the book's model of the documented behaviour, not the provider's code. It ignores three real details: caches are separate per model and per workspace, parallel requests cannot read an entry until the first response has started, and a run of tool calls counts as one lookback position. `test_cache_sim.py` pins down the behaviour it does implement.

## Case: Kvartal caches a filing and the bill goes up

Kvartal answers analysts' questions over earnings calls and financial filings. Its Q&A feature sends the full text of the filing, about 30,000 tokens, with every question, plus 600 tokens of instructions. An analyst typically opens one filing and asks around ten questions. The model is `claude-opus-5-5`. All traffic figures in this case are the book's illustration; only the prices are real.

The team reads that cache reads cost a twentieth of normal input and adds a breakpoint after the filing. Their prompt template starts like this:

```text
Current time: 2026-12-01T09:00:40Z
You are Kvartal, an assistant for financial analysts. ...
<filing> ... 30,000 tokens ... </filing>
```

The timestamp was added months earlier so the model could answer "how long ago was this filed?". `ch08/timestamp_demo.py` sends eight questions about one filing, 40 seconds apart, through the simulator:

```text
$ python -m ch08.timestamp_demo
Per-request usage with the breakpoint after the filing:

  timestamp first + breakpoint
    req  uncached   written      read
      1        40    30,608         0
      2        40    30,608         0
      3        40    30,608         0
    ...
  stable first + breakpoint
    req  uncached   written      read
      1        40    30,600         0
      2        40         0    30,600
      3        40         0    30,600
    ...

layout                            uncached   written      read     cost  vs none
no caching                         245,184         0         0   1.0367    100%
timestamp first + breakpoint           320   244,864         0   1.2816    124%
breakpoint after the question            0   245,120         0   1.2816    124%
stable first + breakpoint              320    30,600   214,200   0.2531     24%
```

With the timestamp first, every request has a different first line. No request's prefix matches any earlier one, so every request writes 30,608 tokens at the write price and reads nothing. Caching was "on", the API returned no error, the answers were correct, and the input bill went up by a quarter.

The fix is to move the timestamp out of the prefix. It goes into the user message with the question, after the breakpoint:

```python
def stable_first(at, q):
    return [instructions(), filing(cache="5m"), question(q, prefix=clock(at) + "\n")]
```

Now the first request writes the filing once and the other seven read it. The eight questions cost 24% of the uncached price.

The third row is a different mistake with the same result. The prompt is laid out correctly, but the only breakpoint is at the very end, after the question. Every request stores a prefix that ends in a question nobody will ask again, and nothing was ever stored at the end of the filing for the next request to find. The breakpoint has to sit at the end of the part that repeats.

## What else breaks a prefix

A timestamp is the best-known invalidator. `ch08/breakers.py` shows others on a small chat with tools. Request 1 is sent; request 2 is the same conversation one turn later, with one thing changed:

```text
$ python -m ch08.breakers
change between request 1 and request 2     read from cache  of prompt
nothing changed, one turn appended                   3,800      4,500
tools sent in a different order                          0      4,500
today's date added to the system prompt                  0      4,510
first user message edited                                0      4,500
oldest turn trimmed away                                 0      3,700
```

In real code these come from:

- **Per-request values near the top**: timestamps, request ids, a random example chosen per call.
- **Reordered or changing tools**: tool definitions built from a dictionary or set whose order is not fixed, JSON serialised without sorted keys, or a tool list that differs per user. Tools come first in the prompt, so this invalidates everything.
- **Per-user text in the system prompt**: "The user's name is Dana" at the top means no two users share a prefix. Sometimes that is acceptable; decide it deliberately.
- **Edited history**: rewriting, trimming or re-summarising earlier messages. Chapter 7 showed how to trim in batches so this happens rarely.
- **Changed settings**: switching model always starts a new cache, and some request parameters are part of what is matched. If a hit rate drops after a configuration change, check the provider's list.

The last row deserves a second look. Trimming the oldest turn made the prompt smaller and the request more expensive, because 3,700 tokens at full price cost more than 700 at full price plus 3,800 at the read price.

## Cache lifetime

A cache entry does not live forever. Its **time to live** (TTL) is how long it stays usable after it was last written or read. On Anthropic the default is 5 minutes, and each read resets the clock at no charge; a 1-hour lifetime is available at a write price of 2 times input instead of 1.25.

Whether an entry is still alive when the next request arrives depends on the gap between requests that share the prefix. The second half of `ch08/break_even.py` sends the same eight questions at different spacings:

```text
gap between questions    lifetime   written      read     cost  vs none
1 min                          5m    30,600   214,200   0.2531     24%
4 min                          5m    30,600   214,200   0.2531     24%
4 min                          1h    30,600   214,200   0.3449     33%
6 min                          5m   244,800         0   1.2813    124%
6 min                          1h    30,600   214,200   0.3449     33%
20 min                         1h    30,600   214,200   0.3449     33%
90 min                         5m   244,800         0   1.2813    124%
90 min                         1h   244,800         0   2.0157    194%
```

(Some rows of the script's output are omitted here.) Under five minutes apart, each read refreshes the entry and the 5-minute cache stays warm indefinitely; the 1-hour option only adds cost. At six minutes the 5-minute entry has always just expired, and every request is a write. The 1-hour lifetime rescues gaps between five minutes and an hour. Beyond an hour nothing helps, and the 1-hour setting nearly doubles the bill.

So measure the gaps in your own traffic before choosing. Chat with a person typing: mostly under five minutes, with some long pauses. An agent calling tools in a loop: seconds. A nightly job: no reuse across nights at all.

## The break-even arithmetic

Let `w` be the write multiplier and `r` the read multiplier. A prefix sent `n` times within its lifetime costs `w + (n − 1) × r` times its ordinary price with caching, and `n` times without. The first half of the script tabulates the ratio:

```text
$ python -m ch08.break_even
model                lifetime  write   read       n=1    n=2    n=3    n=5   n=10   n=50   hit rate to break even
claude-opus-5-5         5 min  1.25x 0.050x     125%    65%    45%    29%    17%     7%                     21%
claude-opus-5-5        1 hour  2.00x 0.050x     200%   102%    70%    44%    25%     9%                     51%
claude-haiku-5-5        5 min  1.25x 0.100x     125%    68%    48%    33%    22%    12%                     22%
claude-haiku-5-5       1 hour  2.00x 0.100x     200%   105%    73%    48%    29%    14%                     53%
```

(The `claude-sonnet-5-5` rows are identical to the first two and are left out.) With the 5-minute cache, a prefix used once costs 125% and a prefix used twice costs 65%: caching pays from the second request. With the 1-hour cache it pays from the third. Anthropic's pricing page states the same thing as "after one cache read" and "after two cache reads".

The last column is the more useful form for a production system, where you see a mix of writes and reads. If a fraction `h` of your requests are hits, the average multiplier on the cacheable part is `h × r + (1 − h) × w`. Setting that equal to 1 gives the break-even hit rate, `(w − 1) / (w − r)`: about 21% for the 5-minute cache and about 51% for the 1-hour cache. Below that hit rate, caching costs you money. That number is the one to put on a dashboard alert.

## Explicit breakpoints and automatic caching

There are two ways to say where prefixes end.

With **explicit breakpoints** you mark specific blocks. Anthropic allows up to four per request. This is what Kvartal needs: one marker at the end of the filing.

With **automatic caching** the provider places the breakpoint. On Anthropic you add one field at the top level of the request, and the breakpoint goes on the last cacheable block and moves forward as the conversation grows. That is ideal for multi-turn chat: each request reads everything the previous one wrote and writes only the new turn. Exercise 1 shows the pattern in the usage numbers: reads growing each turn, small writes, nothing uncached.

Automatic placement is wrong for a prompt that ends in something unique, which is the third row of the Kvartal table. Use explicit breakpoints when the prompt has a shared part and a varying tail, or when parts change at different rates (instructions never, a document per session, the conversation per turn). The two can be combined: an explicit marker at the end of the stable part and automatic caching for the conversation after it.

OpenAI's design differs in where it starts from. According to its prompt caching guide (https://developers.openai.com/api/docs/guides/prompt-caching), caching is enabled by default with no request changes: the provider places an implicit breakpoint at the end of the latest eligible message. The minimum cacheable prefix is 1,024 tokens on GPT-5.6 and later. On those models you can also place explicit breakpoints, the default lifetime is 30 minutes with a 12-hour option, and cache writes are charged at 1.25 times the input rate (2.5 times for 12 hours), with reads at 0.1 or 0.05 times. On earlier OpenAI models there is no write charge and only implicit caching. The consequence for you is the same everywhere: you may be getting cache hits you never asked for, or missing ones you assumed, and the prefix rule decides which.

## Laying out a prompt for caching

Chapter 6 said to put stable content first. Here is the full rule: **order the prompt by how often each part changes, slowest first.**

1. Tool definitions, in a fixed order, serialised deterministically.
2. The system prompt: role, rules, output format. No dates, no user names, no request ids.
3. Content shared by many requests: reference documents, few-shot examples.
4. Content shared within a session: the document this user is asking about, the conversation so far.
5. Per-request content: the question, the current time, retrieved snippets.

Put a breakpoint at each boundary where the next part changes more often, as far as your four markers go. When something dynamic "has to" be in the system prompt, it almost never does: the model reads a date in the user message just as well.

Then treat the layout as something that can regress. The usual way caching fails in production is that it worked on the day it shipped and someone later added a field near the top of a template.

## Reading cache hits from usage

The only evidence that caching works is in the usage of real responses. For each request, log the three input counts and compute:

- **Hit rate by tokens**: tokens read ÷ whole prompt. For Kvartal's fixed layout this should be near 100% on every request after the first in a session.
- **Writes without reads**: a route whose requests always show tokens written and never tokens read is paying the premium for nothing.
- **Zeros**: no tokens written and none read means nothing was cached at all, often because the prefix is under the minimum length.

To find an invalidator, log the full request bodies of two consecutive requests and find the first place they differ. Exercise 3 does this for blocks; the first differing block is the cause. Add a test that sends the same request twice and asserts the second one reads from the cache. Anthropic also has a cache diagnostics feature, in beta when checked, that reports where two requests diverged.

### Latency

Caching also makes responses start sooner, because the provider skips processing the cached part. Both providers' documentation describes this benefit without promising figures; Anthropic's says you generally see improved time to first token for long documents. For a 30,000-token filing it is noticeable. Measure it on your own prompts before quoting a number to anyone.

## Case, continued: Kvartal's bill

`ch08/kvartal_bill.py` builds one day of invented traffic: 400 sessions of ten questions each over 115 filings. Most follow-up questions come within three minutes; one in five comes after a pause of 6 to 25 minutes while the analyst reads. It runs the day through the simulator under each layout and multiplies by 30 days.

```text
$ python -m ch08.kvartal_bill
Q&A: 4,000 questions a day over 115 filings, 30 days, claude-opus-5-5, prices checked 1 December 2026

layout                                        uncached     written         read  hit rate   per month
before: no caching                         122,592,000           0            0        0%      15,551
attempt 1: breakpoint, timestamp first         160,000 122,370,784       61,216        0%      19,215
attempt 2: stable first, 5-minute cache        160,000  29,498,400   92,901,600       76%       5,841
attempt 3: stable first, 1-hour cache          160,000   6,456,600  115,943,400       95%       3,104

Nightly summaries: 900 filings a night

standard API, one call per filing                3,683
Batch API                                        1,841

monthly bill                before     after
Q&A                         15,551     3,104
nightly summaries            3,683     1,841
total                       19,234     4,946   (74% lower)
```

Attempt 1 is the timestamp bug at scale: $19,215 a month against $15,551 with no caching. (Its 61,216 tokens read are two requests that happened to arrive in the same second.) Attempt 2 fixes the layout and cuts the Q&A bill to $5,841, with a 76% hit rate. The missing 24% is the reading pauses: a five-minute entry expires while the analyst reads, and the next question pays for a write.

Attempt 3 switches to the 1-hour lifetime. Each write costs more, but there are far fewer of them. A pause no longer loses the entry, and different analysts opening the same popular filing within the hour share it. The hit rate is 95% and the bill $3,104. The 1-hour option won here because of the shape of this traffic. With steady sub-five-minute traffic it would have lost. The simulator exists so that you can replay your own request log and see which case you are in.

## Batch APIs

The second line item is different in kind. Every night Kvartal summarises about 900 newly published filings, one model call each, so the summaries are ready in the morning. Nobody is waiting for any individual response.

A **batch API** accepts a large set of requests at once, processes them asynchronously, and makes the results available later, at a lower price. You trade immediacy for cost. Anthropic's Message Batches API (https://platform.claude.com/docs/en/build-with-claude/batch-processing) charges 50% of standard prices for both input and output. A batch holds up to 100,000 requests or 256 MB; most batches finish within an hour; a batch that has not finished in 24 hours expires; results stay available for 29 days. OpenAI has a Batch API with half-price rates on its price list as well.

For Kvartal that halves the summaries from $3,683 to $1,841 a month, for a change in how the job submits work.

What changes in your code:

- Every request carries an id you choose (`custom_id`). Results come back in any order, so you join them to your records by id, never by position.
- Each request succeeds or fails on its own. A batch can come back with 897 successes, two errors and one expiry. Your job must collect the failures and resubmit them.
- There is no streaming and no conversation. Each request is independent.
- You need somewhere to keep the batch id and a way to check on it later: a poll loop or a scheduled task.

`ch08/batch_local.py` imitates that contract locally so the surrounding logic can be tested offline. Results come back reversed, and one request fails the first time:

```text
$ python -m ch08.batch_local
attempt 1: submitted 8, first result back is filing-008, succeeded 7, failed ['filing-005']
attempt 2: submitted 1, first result back is filing-005, succeeded 1, failed []
  filing-001: Summary: revenue $307.1 million, up 4% year over year.
  filing-002: Summary: revenue $314.2 million, up 5% year over year.
  filing-003: Summary: revenue $321.3 million, up 6% year over year.
8 of 8 summaries stored
cost at standard prices $1.0912, at batch prices $0.5456
```

Batching and caching stack: Anthropic's pricing page says the cache multipliers apply on top of the batch discount. It helps when the batch's requests share a long prefix, such as 900 different questions against one long rulebook. Kvartal's summaries share only 600 tokens of instructions, so there is little to gain. Hits inside a batch are best effort, because requests run concurrently and in no set order; the batch documentation suggests the 1-hour lifetime for shared context.

Use a batch for anything nobody is waiting on: nightly summaries, classifying a backlog, running an evaluation set, back-filling a new field over old records. Do not use it for anything a user is watching.

## Token budgets

Caching and batching lower the price of the tokens you use. A **token budget** limits how many you use: a cap, set in advance, on the tokens a request, feature, user or customer may consume. Budgets exist because the worst case of an LLM feature is unbounded by default. One user pasting a 400-page document, one retry loop, or one customer's script hammering your endpoint can each produce a bill nobody planned.

There are three levels, all in `ch08/budgets.py`.

**Cap the output.** Every request sets a maximum number of output tokens (chapter 2). Choose it per feature from what a good answer needs, with headroom, and handle the stop reason that says the cap was hit. A truncated answer presented as complete is a bug. On a reasoning model the cap has to cover thinking as well as the visible answer.

**Budget the input per feature.** Count the prompt before sending (chapter 6) and refuse or shrink it if it is over the feature's limit. This is where runaway context gets caught, before it costs anything.

**Limit usage per user and per tenant.** A tenant is one customer organisation of your product. Keep a running count of tokens used in a period and check it before each call.

```python
def chat(self, messages, system, feature, tenant):
    budget = self.budgets[feature]
    prompt = estimate_tokens(system + "".join(str(m["content"]) for m in messages))
    if prompt > budget.max_input_tokens:
        raise BudgetExceeded(...)
    # Reserve the worst case before calling, so two requests cannot both spend the last tokens.
    if prompt + budget.max_output_tokens > self.tenants.remaining(tenant):
        raise BudgetExceeded(...)
    reply = self.model.chat(messages, system=system, max_tokens=budget.max_output_tokens)
    self.tenants.record(tenant, reply.input_tokens + reply.output_tokens)
    return reply
```

The model here is scripted, including one reply that reports the output cap as its stop reason:

```text
$ python -m ch08.budgets
1. in budget: 29,724 in, 17 out, stop_reason=end_turn
2. output cap hit: 400 out, stop_reason=max_tokens -> tell the user the answer was cut short
3. refused before sending: filing_qa: prompt is about 59,431 tokens, the feature's input budget is 32,000
4. after 8 requests: tenant northwind has 11,682 tokens left today; this request may need 30,124
5. another tenant is unaffected: 29,724 in, tenant contoso has 220,259 left
```

Design points a review will raise:

- **Check before, record after.** The check uses an estimate and the worst-case output; the ledger records actual usage from the response.
- **Decide what "over budget" does.** Refusing is one option. Others: a shorter answer, a smaller model, a queue, or a message that the limit resets tomorrow. Exercise 4 degrades to a short answer before it refuses.
- **Budget in the unit you are billed in.** A token count treats a cache read like full-price input. For spend control, keep the ledger in dollars computed from usage; for abuse control, tokens or requests are enough.
- **Budgets are not rate limits.** The provider's rate limit caps your whole account per minute. Your budgets divide that capacity fairly among your users and protect your margin. You need both. Book 6 covers the operational side: shared counters, alerts and spend dashboards.

## Estimating monthly cost before building

A cost estimate belongs in the design document of any LLM feature. It needs five inputs: requests per day, stable prompt tokens, variable prompt tokens, output tokens, and the expected cache hit rate, plus a multiplier for the extra calls that retries, repair loops and tool round trips add. `ch08/estimate.py` runs low, expected and high scenarios for an imagined Q&A widget across three models:

```text
$ python -m ch08.estimate
Earnings-call Q&A widget, dollars per month (prices checked 1 December 2026)

scenario   requests/day     claude-opus-5-5   claude-sonnet-5-5    claude-haiku-5-5
low                 500                 242                 121                   6
expected          2,000               1,560                 780                  40
high              8,000              12,979               6,490                 329

expected scenario on claude-opus-5-5: $2,495 without caching, $1,560 with it, $0.0260 per request
```

The spread is the point. Between the low scenario on the small model and the high scenario on the large one there is a factor of about 2,000. An estimate with one number hides that. Present the range, say which assumption drives it (here, volume and model choice), and convert it to cost per request so it can be compared with what a request is worth to the business. Then measure real token counts in the first week and replace the guesses. Token estimates made from character counts, like this book's `estimate_tokens`, can be off by a wide margin on a real tokenizer; use the provider's token counting for anything you will be held to.

## Response caching

Prompt caching makes the model's reading cheaper. **Response caching** skips the model entirely: store the answer and return it when the same request comes again.

An exact cache keys on a hash of everything that determines the answer: model, system prompt, messages, and whose data is involved. It is safe and its hit rate is usually low, because people rarely type the same thing character for character. It earns its place for repeated machine-generated requests, such as re-running a pipeline over unchanged inputs.

A **semantic cache** returns a stored answer when a new question is similar enough in meaning to an earlier one, usually judged by comparing embeddings (numeric representations of text; Book 3 explains them). `ch08/response_cache.py` uses word overlap as a toy stand-in for that similarity:

```text
exact + semantic, threshold 0.7
  What was revenue in Q3 2026?       Q3 2026 revenue was $412.6 million.    model call
  What was revenue in Q3 2026?       Q3 2026 revenue was $412.6 million.    exact hit
  what was the revenue in Q3 2026    Q3 2026 revenue was $412.6 million.    semantic hit (0.86) on "What was revenue in Q3 2026?"
  What was revenue in Q2 2026?       Q3 2026 revenue was $412.6 million.    semantic hit (0.71) on "What was revenue in Q3 2026?"   <-- WRONG
  model calls: 1 of 4
```

The paraphrase is served from cache, correctly. So is the question about a different quarter, incorrectly: one token apart in wording and entirely different in meaning. Real embedding similarity has the same weakness with numbers, dates, names and negations. The other risks are serving one customer's answer to another when the key omits the tenant or the document, serving stale answers after the underlying data changes, and hiding the model's improved behaviour after an upgrade. A semantic cache suits high-volume, low-stakes, non-personal questions with an expiry time and a conservative threshold. It does not suit financial figures. Book 6 treats response caching as an operations topic.

## Tool walkthrough: Anthropic prompt caching and the Message Batches API

This is Kvartal's fix written against the Anthropic Python SDK. The code follows Anthropic's prompt caching and batch processing documentation (URLs above, checked on 1 December 2026) and the SDK reference for those features. It was written from the documentation and was not executed for this book.

The Q&A request with one explicit breakpoint at the end of the filing and the 1-hour lifetime:

```python
import anthropic

client = anthropic.Anthropic()  # reads the API key from the environment

response = client.beta.messages.create(
    model="claude-opus-5-5",
    max_tokens=16000,
    # Lets the API re-run the request on another model if this one declines it.
    betas=["server-side-fallback-2026-07-01"],
    fallbacks="default",
    system=[
        {"type": "text", "text": INSTRUCTIONS},
        {
            "type": "text",
            "text": filing_text,
            "cache_control": {"type": "ephemeral", "ttl": "1h"},
        },
    ],
    messages=[{"role": "user", "content": f"Current time: {now}\n\n{question}"}],
)

usage = response.usage
print(usage.cache_creation_input_tokens)  # tokens written to the cache
print(usage.cache_read_input_tokens)      # tokens read from the cache
print(usage.input_tokens)                 # uncached tokens only
```

`cache_control` on a block is the breakpoint. Without `"ttl": "1h"` the lifetime is 5 minutes. The simulator's `Block(..., cache="1h")` is this marker, and `PromptCache.send` returns the three numbers printed at the end. For a multi-turn chat, automatic caching is one top-level argument, `cache_control={"type": "ephemeral"}`, with no markers on blocks.

The nightly summaries as a batch:

```python
import time

from anthropic.types.message_create_params import MessageCreateParamsNonStreaming
from anthropic.types.messages.batch_create_params import Request

batch = client.messages.batches.create(
    requests=[
        Request(
            custom_id=filing_id,
            params=MessageCreateParamsNonStreaming(
                model="claude-opus-5-5",
                max_tokens=16000,
                system=SUMMARY_INSTRUCTIONS,
                messages=[{"role": "user", "content": text}],
            ),
        )
        for filing_id, text in filings.items()
    ]
)

while True:
    batch = client.messages.batches.retrieve(batch.id)
    if batch.processing_status == "ended":
        break
    time.sleep(60)

to_retry = []
for result in client.messages.batches.results(batch.id):
    if result.result.type == "succeeded":
        message = result.result.message
        save_summary(result.custom_id, next(b.text for b in message.content if b.type == "text"))
    else:  # "errored", "canceled" or "expired"
        to_retry.append(result.custom_id)
```

`save_summary` and `filings` are Kvartal's own. This replaces the `LocalBatch` class in `batch_local.py`; the code around it (ids, joining by `custom_id`, the retry list) is the same. A `custom_id` may contain only letters, digits, hyphens and underscores, up to 64 characters. In production, store the batch id and check it from a scheduled job; do not hold a process open in a loop.

The same ideas exist elsewhere. OpenAI caches by default as described above and has its own Batch API, and other providers have their own versions of both features. The prefix rule and the break-even arithmetic carry over; the multipliers, minimums and lifetimes do not, so read each provider's page.

## Common mistakes

- **Dynamic content at the top of the prompt.** A timestamp, request id or user name before the stable content defeats caching for everything after it.
- **A breakpoint after the varying part.** Each request writes a prefix nobody will read. Mark the end of the shared content.
- **Never looking at usage.** Caching fails silently. If you do not log written and read tokens, you do not know whether it works.
- **Non-deterministic serialisation.** Tools or JSON context rendered in a different order on different requests or servers.
- **Choosing the lifetime by feel.** The 1-hour cache loses money on steady traffic and saves it on pauses. Replay real gaps.
- **Caching a prefix that is too short.** Under the model's minimum nothing is cached and no error is raised.
- **Multiplying the wrong usage field.** Anthropic's input count excludes cached tokens; OpenAI's includes them.
- **Running offline work through the live API.** Anything nobody is waiting for should be a batch at half price.
- **Matching batch results by position.** Results arrive in any order and some fail. Join on your id and resubmit failures.
- **No output cap and no per-tenant limit.** The worst case is then whatever one user or one bug decides.
- **A semantic cache over facts.** Similar wording is not the same question.

## Summary

You pay for input and output tokens, and input usually dominates. Prompt caching stores the processed beginning of a prompt and bills repeats of it at a small fraction of the input price, after a first write that costs a premium. It works only on an exact match from the first token, so prompts are laid out slowest-changing first with breakpoints at the boundaries, and anything per-request goes last. An entry lives for minutes, is refreshed by use, and pays for itself from the second request; in production you need roughly a fifth of requests to be hits to break even on the default lifetime. Verify with the usage fields, because a broken cache raises no error. Work that nobody is waiting for goes to a batch API at half price, joined by id and retried per request. Budgets cap output, input and per-tenant usage so the worst case is bounded, and a range estimate of monthly cost belongs in the design before the feature is built. Response caching skips the model altogether and is safe only when the key captures everything that determines the answer.

## Terms introduced

- **input tokens**: the tokens in everything a request sends to the model, billed at the input price.
- **output tokens**: the tokens the model generates in its response, including any thinking, billed at the higher output price.
- **cached tokens**: input tokens that the provider served from its prompt cache and billed at a reduced rate.
- **prompt caching**: a provider feature that stores the processed beginning of a prompt so later requests with the same beginning are cheaper and faster.
- **cache prefix**: the part of a prompt, from its first token up to a breakpoint, that is stored and must match exactly to be reused.
- **cache breakpoint**: a marker in a request that says where a cacheable prefix ends.
- **cache hit**: a request whose beginning matched a stored prefix, so those tokens were read from the cache.
- **cache write**: a request that stores a new prefix in the cache, on some providers at a higher price than ordinary input.
- **time to live**: how long a cache entry stays usable after it was last written or read.
- **batch API**: an endpoint that processes many requests asynchronously at a lower price and returns the results later.
- **token budget**: a limit set in advance on the tokens a request, feature, user or tenant may consume.
- **semantic cache**: a response cache that returns a stored answer when a new request is similar in meaning to an earlier one.

## Interview questions

**1. How does prompt caching work, and what does it not do?**

The provider stores the processed form of the beginning of a prompt, up to a breakpoint. A later request that is identical from the first token to that point reads it from the cache and is billed a small fraction of the input price for those tokens, and starts responding sooner. The first request pays a write premium on some providers. It does not cache answers: the model still generates a new response, and output tokens cost the same.

**2. You enabled caching and the bill went up. What do you check?**

The usage fields. If requests show tokens written and almost none read, every request is paying the write premium and matching nothing. The cause is something changing inside the prefix: a timestamp or id near the top, tools serialised in a varying order, per-user text in the system prompt, or edited history. Or the breakpoint sits after the per-request content. Or requests are further apart than the lifetime. I would diff two consecutive request bodies to find the first difference, fix the layout, and add a test that a repeated request reads from the cache.

**3. How would you lay out a prompt containing tools, instructions, a long document, a conversation and a question?**

In order of how rarely each changes: tools in a fixed deterministic order, then the system instructions, then the document, then the conversation, then the question and anything per-request such as the current time. Breakpoints go at the end of the instructions if they are shared across documents, at the end of the document, and on the latest turn or via automatic caching for the conversation. Nothing dynamic goes above the first breakpoint.

**4. When does caching pay for itself?**

With a write multiplier `w` and read multiplier `r`, a prefix used `n` times costs `w + (n − 1)r` against `n` uncached. With a 1.25 write and a 0.1 or lower read, it pays from the second use; with a 2.0 write for a longer lifetime, from the third. Across mixed traffic the break-even hit rate is `(w − 1)/(w − r)`, about 21% for the short lifetime and about half for the long one on the prices I last checked. I would confirm the current multipliers in the provider's documentation.

**5. How do you choose between a short and a long cache lifetime?**

By the gaps between requests that share a prefix. If they are shorter than the short lifetime, each read refreshes the entry and the longer option only raises the write price. If gaps often fall between the two lifetimes, such as users pausing to read, the longer one turns misses into hits and usually wins despite the dearer write. If gaps exceed both, neither helps. I would replay real traffic timestamps through a small simulator or run an A/B on hit rate and cost.

**6. When would you use a batch API, and what does it change in your code?**

For work where nobody is waiting on an individual result: nightly summaries, backlog classification, evaluations, back-fills. It is typically half price, with results in minutes to hours and a deadline of about a day. The code submits requests with my own ids, stores the batch id, polls or is scheduled to check status, joins results by id because order is not guaranteed, and resubmits the individual requests that errored or expired. No streaming, and each request is independent.

**7. How do you stop one customer or one bug from running up the bill?**

Layers of budget. A maximum output per feature, with the truncation stop reason handled. An input budget checked by counting tokens before sending. Per-user and per-tenant allowances per day or month, checked before the call with the worst case reserved and recorded after from actual usage, with a defined behaviour when exceeded: degrade, queue or refuse with a clear message. Plus alerts on spend and on cache hit rate, since a caching regression looks like a traffic spike on the bill.

**8. What is the difference between prompt caching and a semantic response cache, and what are the risks of the second?**

Prompt caching reuses the provider's processing of an identical prompt prefix; the model still answers and the answer is unaffected. A semantic cache returns a previously generated answer when a new question is similar to an old one, with no model call. Its risks are false matches, where questions that look alike differ in a number, date, name or negation; leaking answers across users or tenants if the key does not scope them; and staleness when the data or model changes. I would restrict it to low-stakes, non-personal, high-volume questions with a strict threshold and expiry.

## Exercises

Solutions are in `code/ch08/solutions/`.

1. **A conversation's cache signature.** Use the simulator to run a 12-turn conversation with automatic caching (a breakpoint on the last block of each request), one reply every 30 seconds. Print uncached, written and read tokens per turn and the total cost against no caching. Then insert a 7-minute pause before turn 7 and explain what changes. Solution: `ex1_conversation.py`.
2. **Two breakpoints.** Kvartal's instructions grow to 4,000 tokens and are the same for every filing. Three analysts ask four questions each about three different filings. Compare one breakpoint after the filing with two breakpoints, one after the instructions with a 1-hour lifetime and one after the filing. Why must the longer-lived entry come first? Solution: `ex2_two_breakpoints.py`.
3. **Find the invalidator.** Write a function that takes two logged requests as lists of blocks and reports the first block that differs and how many tokens before it were identical. Use it to show that serialising tool definitions with sorted keys fixes a cache broken by a reordered tool registry. Solution: `ex3_find_invalidator.py`.
4. **A per-user budget that degrades.** Add a per-user daily allowance inside the tenant's allowance. When a user cannot afford a full answer but can afford a short one, lower the output cap instead of refusing; refuse only when even the short answer does not fit. Solution: `ex4_user_budget.py`.
