# Chapter 9: Choosing a model per task

## What you will learn

- The dimensions a model choice is made on: capability, price, speed, context size, modalities, hosting and data terms.
- A working method: prove the task with the most capable model, then step down against a fixed test set.
- How reasoning effort changes cost and latency within one model, and why public benchmarks rarely settle your choice.
- How to build a router and a cascade, and how to detect that a small model is unsure.
- What a fallback to another provider needs before you can rely on it.
- How to pin model versions, plan for deprecation, and decide when an open-weight model is worth considering.

Every call in this book so far has gone to "the model", as if there were one. There are dozens, from several providers, and the same provider sells several sizes at prices that differ by a factor of ten or more. **Model selection** is deciding which model handles which task in your application. It is an engineering decision made with measurements, and it is rarely one decision: a product with five features usually ends up with two or three models behind it.

This chapter builds the measurements. All code is in `code/ch09/`. The models are scripted stand-ins, and every price, latency and accuracy figure produced by that code is the book's illustration, not a measurement of any real model. Where the text quotes a real provider's numbers, it says which documentation page they came from and when.

## The dimensions of a model choice

Seven properties matter. The first three trade against each other; the last four are usually constraints that rule models in or out.

**Capability** is how hard a task the model can do correctly: how many steps of reasoning it can hold together, how well it follows a long instruction, how it copes with ambiguous or messy input. No single number describes it. For your purposes, capability is the model's score on your own test set.

**Price** is charged per token, with input and output priced separately and output costing several times more (chapter 8 covered the arithmetic, along with the discounts for cached input and batch jobs). Price per token is not cost per task. A model that needs a second attempt, or that writes 400 tokens of reasoning before a ten-token answer, can cost more per task than a model with a higher list price.

**Speed** has two parts. Time to first token is how long the user waits before anything appears. Output speed, in tokens per second, decides how long the rest takes. A classifier that returns ten tokens cares about the first; a feature that writes a page cares about the second. Report latency as a distribution, with a 95th percentile (the value 95% of requests are at or under), because the slow tail is what users remember.

**Context size** is how many tokens fit in one request (the context window from chapter 1). It only matters if your requests are large. Chapter 6 showed that filling a large window has its own quality cost, so a bigger window is a limit you are allowed to approach, not a target.

**Modalities** are the kinds of input and output the model handles: text, images, PDFs, audio. If the feature reads scanned invoices, models without image input are out, whatever they cost. Chapter 11 covers these inputs.

**Where it is hosted** covers which company runs the model and in which region. You can call a provider's own API, call the same model through a cloud platform you already have a contract with, or run an open model yourself. Hosting decides data residency, which rate limits you get, and whether procurement takes a day or a quarter.

**Data terms** are what the host may do with what you send: how long requests are retained, whether they can be used for training, whether a zero-retention option exists, and which compliance certifications apply. For Lexa's contracts or Journa's consultations these terms are a hard gate. Read them before you run a single test, because a model you are not allowed to use is not a candidate.

## Model tiers

Providers sell their models in tiers, as chapter 1 mentioned: a **model tier** is a size class within one provider's lineup. Names differ, but the shape is the same three steps.

- A **large** tier: the most capable, the slowest and the most expensive. Good for multi-step reasoning, long documents with subtle questions, code changes across files, and anything where one wrong answer is costly.
- A **medium** tier: most of the capability at a fraction of the price, and faster. This is where most production traffic for chat, summarising, extraction and question answering ends up.
- A **small** tier: fast and very cheap. Good for classification, routing, simple extraction, short rewrites and high-volume work, and for the many small helper calls inside a larger system.

As one concrete example, here is how Anthropic described its lineup on its models overview page (https://platform.claude.com/docs/en/about-claude/models/overview, checked 1 December 2026):

| Model | Provider's description | Comparative latency | Input / output price per million tokens | Context window |
| :-- | :-- | :-- | :-- | :-- |
| Claude Fable 5.2 | For demanding reasoning and long-horizon agentic work | Moderate | $8 / $40 | 1M tokens |
| Claude Opus 5.5 | For long-running agentic coding and knowledge work | Moderate | $4 / $20 | 1M tokens |
| Claude Sonnet 5.5 | The best combination of speed and intelligence | Fast | $2 / $10 | 1M tokens |
| Claude Haiku 5.5 | For high-volume, latency-sensitive tasks such as classification, extraction, and routing | Fastest | From $0.10 / $0.50 | 1M tokens |

The names and numbers will be out of date when you read this. What will still hold is the size of the gap within one lineup, here a factor of 80 on input tokens. This book does not compare one provider's models with another's, because that comparison only means something on your task.

## Start capable, then step down

When a task is new, you do not yet know whether any model can do it with your prompt and your context. Answer that question first, with the most capable model you are allowed to use.

1. **Build a test set.** Thirty to a hundred real inputs with the correct outputs, including the awkward ones. Chapter 3 used a fixed test set to compare prompt versions; this is the same tool pointed at a different variable.
2. **Run the most capable model.** If it fails, the problem is the prompt, the context or the task definition. A cheaper model will not fix any of those, so do not start with one.
3. **Once it works, try the next tier down** with the same prompt and the same test set. Read every case where the smaller model fails.
4. **Stop at the cheapest option that meets the bar you set in advance.** Decide the bar before you look at the results: "at least 95% correct on routine tickets and no worse than the large model on refunds over $200", not "about as good".

Going the other way wastes time: when a small model fails you cannot tell whether the task is too hard for it or your prompt is unclear. And when a smaller model does fail in step 3, give it one honest round of prompt work before concluding it cannot do the task, because a prompt tuned on one model is fitted to that model.

## Case: Helpline uses one large model for everything

Helpline, the support assistant for an online electronics shop, labels every incoming ticket with an intent (order status, refund, shipping and so on) so that it can be sent to the right queue or answered automatically. The team built it on a large model, it worked, and nobody looked again. Volume is now 40,000 tickets a day. The bill for this one step is noticeable, and each label takes about three seconds, which the support agents feel as a delay before a ticket appears in their queue.

The team builds a test set: 40 real tickets with the correct intent, checked by the support lead. Twenty-eight are routine. Twelve were chosen because they are hard: two intents in one message, a customer who writes in Spanish, a complaint that hides its real request.

```text
{"id": "T07", "text": "How long does a refund take to show up?", "intent": "return_refund", "hard": false}
{"id": "T29", "text": "My headphones stopped working after three weeks. I don't want a repair, I want my money back.", "intent": "return_refund", "hard": true}
{"id": "T30", "text": "I cancelled order A-6001 yesterday but my card was still charged today.", "intent": "payment", "hard": true}
```

Thirty per cent hard tickets is far more than real traffic contains. That is deliberate, because the hard ones are where models differ, and it has a consequence for reading the results that comes up later.

### The scripted tiers

Offline, the three models are `ScriptedModel`s defined in `ch09/tiers.py`. Each looks up the ticket and returns the correct intent with high confidence, except on the tickets listed in its script:

```python
SMALL_SCRIPT: dict[str, tuple[str, float]] = {
    "T05": ("order_status", 0.71),   # right, but unsure
    "T29": ("warranty", 0.62),
    "T30": ("order_change", 0.91),   # wrong and sure of itself
    "T38": ("account", 0.93),        # wrong and sure of itself
    "T40": ("billing", 0.83),        # a label that is not in the list
    ...
}
```

The small model is wrong on ten of the twelve hard tickets, the medium one on five, the large one on one. A real model does not know the right answer and then choose to get it wrong; the script only reproduces the pattern you typically see, where the tiers agree on routine inputs and separate on hard ones. Your own gaps will be different and may be much smaller.

A `Tier` bundles a model with a price and a latency model:

```python
@dataclass(frozen=True)
class Tier:
    name: str
    model: Model
    usd_per_mtok_in: float    # dollars per million input tokens
    usd_per_mtok_out: float   # dollars per million output tokens
    base_latency_s: float     # time before the first output token
    s_per_output_token: float

    def cost(self, reply: Reply) -> float:
        return (reply.input_tokens * self.usd_per_mtok_in + reply.output_tokens * self.usd_per_mtok_out) / 1_000_000

    def latency(self, reply: Reply) -> float:
        """Simulated, not slept: a fixed wait plus time for each output token."""
        return self.base_latency_s + reply.input_tokens * 0.0002 + reply.output_tokens * self.s_per_output_token
```

The illustrative prices are $10 and $40 per million input and output tokens for large, $2 and $8 for medium, $0.20 and $0.80 for small. Latency is computed, not waited for, so the scripts finish instantly. Token counts come from the book's rough `estimate_tokens` (four characters per token), which is another reason to treat the dollar figures as illustration. With `AIBOOK_LIVE=1` the three tiers call three real models, but the prices in the file stay illustrative until you replace them, and the latency is still the simulated formula; live mode was not run for this book.

Each tier gets the same system prompt, which lists the eight intents and asks for JSON with an intent and a confidence between 0 and 1. The reply is parsed strictly, and an intent that is not in the list counts as no answer:

```python
def parse(text: str) -> tuple[str | None, float]:
    """Read the model's JSON. An intent outside the list counts as no answer."""
    try:
        data = json.loads(text)
        intent, confidence = data["intent"], float(data["confidence"])
    except (ValueError, KeyError, TypeError):
        return None, 0.0
    return (intent if intent in INTENTS else None), confidence
```

### One model for everything, four ways

```text
$ python -m ch09.compare
40 tickets: 28 routine, 12 hard

option                  correct   hard   $/1,000    $/day  mean s  p95 s
large                     39/40  11/12      8.52      341    2.88   2.92
medium                    35/40   7/12      0.82       33    0.85   0.86
medium (high effort)      38/40  10/12      2.90      116    2.41   2.43
small                     30/40   2/12      0.05        2    0.33   0.35

large wrong on: T31
medium wrong on: T30, T31, T32, T36, T38
medium (high effort) wrong on: T31, T38
small wrong on: T29, T30, T31, T32, T33, T34, T35, T36, T38, T40
```

`$/1,000` is the cost of a thousand tickets and `$/day` is that cost at 40,000 tickets. Read the rows before the totals.

The small model gets every routine ticket right and almost every hard one wrong, at about 1/170 of the large model's cost and a ninth of its latency. If the team had looked only at "30 of 40", they would have rejected it. If they had tested only on routine tickets, they would have shipped it and misrouted the hard ones.

T31 (a parcel left in the rain, labelled `shipping`) is wrong for every model; they all say `warranty`. When all models disagree with a label, question the label. Here the support lead confirms it, so the fix is a sentence in the prompt.

## Reasoning effort: a second dial

The third row is the same medium model with a different setting. Chapter 1 described reasoning models, which work through a problem in hidden text before answering. Current APIs let you say how much of that to do. The amount is usually called **reasoning effort**, and it is a second dial next to model size.

On the Anthropic API, for example, it is a request parameter (from the `claude-api` reference for the Anthropic SDK, checked 1 December 2026):

```python
response = client.messages.create(
    model="claude-sonnet-5-5",
    max_tokens=1024,
    output_config={"effort": "low"},  # low | medium | high | xhigh | max
    messages=[{"role": "user", "content": ticket_text}],
)
```

The same reference notes that defaults differ by model, so set the level explicitly instead of inheriting one. Other providers have an equivalent setting under their own names.

Effort is not free. Reasoning tokens are billed as output tokens, the expensive kind, and they take time to generate. In the scripted table, high effort lifts medium from 35 to 38 correct, multiplies its cost by 3.5, and makes it almost as slow as the large model. Whether that is a good trade depends on the task: classification and short chat often gain little from more reasoning, while multi-step analysis gains a lot.

Try the effort dial on one model before you build anything with two models. A single model is simpler to operate, has one prompt to maintain, and keeps one prompt cache (caches are per model, as chapter 8 explained).

## Why public benchmarks rarely settle your choice

A **benchmark** is a public, fixed set of tasks with a scoring method, used to compare models: coding problems, exam questions, multi-step tool tasks. Leaderboards rank models by their scores. They are a reasonable way to draw up a shortlist and a poor way to make the final choice, for four reasons.

- **The tasks are not your task.** A benchmark of competition maths says little about whether a model labels Helpline tickets correctly or quotes a contract faithfully.
- **Differences at the top are small and noisy.** Two models one point apart on a leaderboard can swap places on your data.
- **Scores depend on the setup.** The prompt, the tools available, the effort setting and the number of attempts all move the number, and they are not your setup.
- **Popular benchmarks leak.** Their questions end up in training data, and providers tune for them, so a score can overstate how the model handles something new.

Use them to pick three candidates, then run your 40 cases.

## Routing

The table shows that the small model is as good as the large one on routine tickets. So send it the routine tickets. **Routing** means deciding, before the main model call, which model handles a request. The decision is made by something cheap: a rule, or a small classifier.

Helpline's first router is a rule. A ticket that is short and mentions exactly one recognisable topic goes to the small model; everything else goes to the large one.

```python
TOPIC_WORDS: dict[str, tuple[str, ...]] = {
    "order_status": ("where is", "track", "status", "arrive"),
    "return_refund": ("refund", "return", "money back"),
    "payment": ("charge", "card", "invoice"),
    ...
}

def looks_easy(text: str) -> bool:
    """One recognisable topic and a short message: send it to the small model."""
    return len(topics(text)) == 1 and len(text.split()) <= 25


def route(ticket: Ticket, cheap: Tier, strong: Tier) -> Result:
    return classify(cheap if looks_easy(ticket.text) else strong, ticket)
```

A router is itself a classifier, with two kinds of error. Sending an easy ticket to the large model wastes money. Sending a hard ticket to the small model costs quality, and nothing downstream notices. The rule above makes both, as the next section's output shows.

Routers in production are often keyed on something you already know instead of on the text: the feature the request came from, the customer's plan, the size of the attached document, whether the request needs image input. That kind of routing is free and never wrong. When the text has to decide, a small trained classifier usually beats keyword rules; chapter 12 builds one.

## Cascades

A **cascade** makes the decision after a model call instead of before it. Every request goes to the small model first. If the result looks reliable, you keep it. If not, you **escalate**: send the same request to the larger model and use its answer.

```python
def unsure(result: Result, threshold: float) -> bool:
    return result.intent is None or result.confidence < threshold


def cascade(ticket: Ticket, cheap: Tier, strong: Tier, threshold: float = 0.80) -> Result:
    first = classify(cheap, ticket)
    if not unsure(first, threshold):
        return first
    second = classify(strong, ticket)
    # The user waited for both calls and you paid for both.
    return Result(
        ticket.id,
        second.intent,
        second.confidence,
        cost=first.cost + second.cost,
        latency=first.latency + second.latency,
        path=f"{first.path}>{second.path}",
    )
```

The whole design rests on `unsure`. These are the signals available, roughly from most to least trustworthy.

- **The output fails validation.** The intent is not in the list, the JSON does not parse, a required field is missing. This check is free and certain. Ticket T40, where the small model answers `billing`, is caught this way.
- **A code check on the content fails.** The extracted total does not equal the sum of the lines; the cited quote is not in the document (chapter 10 builds that check).
- **Two attempts disagree.** Run the small model twice, or with two phrasings of the prompt, and escalate when the answers differ. It doubles the small model's cost, which is usually still small.
- **Token probabilities.** Some APIs return the probability the model assigned to each output token. A low probability on the label token is a real signal for classification, where it is available.
- **The model says so.** You ask for a confidence number or an "unsure" option, as Helpline does. This is the easiest to build and the least reliable. A model's stated confidence is more text it generated; it tends to be too high, and it is highest on exactly the errors you most want to catch.
- **A rule about the input.** Refund above $200, a legal threat, a VIP customer: escalate regardless of what the small model says.

Here are the router and the cascade next to the single-model options.

```text
$ python -m ch09.routing
option                  correct   hard   $/1,000    $/day  mean s  p95 s
large                     39/40  11/12      8.52      341    2.88   2.92
medium                    35/40   7/12      0.82       33    0.85   0.86
medium (high effort)      38/40  10/12      2.90      116    2.41   2.43
small                     30/40   2/12      0.05        2    0.33   0.35
router                    35/40   7/12      2.17       87    0.97   2.88
cascade                   37/40   9/12      2.41       96    1.13   3.23

router: 30 of 40 tickets went to the small model; wrong on T31, T32, T34, T35, T40
        hard tickets the rule sent to the small model: T32, T34, T35, T37, T39, T40
cascade: 11 of 40 tickets escalated; wrong on T30, T31, T38
        escalated although the small model was right: T05, T17, T39

Re-weighted to production traffic (90% routine, 10% hard):
option                 accuracy    $/day  mean s
large                     99.2%      340    2.88
medium                    95.8%       33    0.85
medium (high effort)      98.3%      116    2.41
small                     91.7%        2    0.34
router                    95.8%       63    0.79
cascade                   97.5%       50    0.74
```

### Reading the result

**The router** sent six hard tickets to the small model, and the small model got four of them wrong. Look at why T34 went there: "Can I swap the charger in my order for the 65W one before it ships?" The keyword `charge` matched `charger`, so the rule saw one topic, payment, and called the ticket easy. Keyword rules fail like this all the time, and exercise 3 shows that fixing this one breaks another. The router ends level with the medium model on quality, at more than twice its cost.

**The cascade** escalated 11 tickets. Eight of them were tickets the small model had wrong, so escalation fixed them (except T31, which the large model also gets wrong). Three were tickets the small model had right but was unsure about; those escalations were wasted money. And two errors remain that no threshold near 0.8 can catch: on T30 and T38 the small model is wrong with a confidence above 0.9. A cascade can never be better than its "unsure" detector, and confidently wrong answers go straight through.

**The tail got worse.** The cascade's mean latency is 1.13 seconds against 2.88 for the large model, but its 95th percentile is 3.23 seconds, slower than the large model alone, because an escalated ticket waits for both calls.

**The test set is not the traffic.** The first table is computed on a set that is 30% hard. The second block re-weights each ticket by how common its kind is in production, where the support lead estimates 10% are hard:

```python
def at_traffic_mix(tickets: list[Ticket], results: list[Result], routine_share: float = 0.90) -> tuple[float, float, float]:
    n_hard = sum(t.hard for t in tickets)
    weight = {True: (1 - routine_share) / n_hard, False: routine_share / (len(tickets) - n_hard)}
    accuracy = sum(weight[t.hard] for t, r in zip(tickets, results) if r.intent == t.intent)
    cost = sum(weight[t.hard] * r.cost for t, r in zip(tickets, results))
    latency = sum(weight[t.hard] * r.latency for t, r in zip(tickets, results))
    return accuracy, cost * TICKETS_PER_DAY, latency
```

At that mix the cascade costs $50 a day against $340 for the large model, is correct on 97.5% of tickets against 99.2%, and is faster on average than every option except the small model alone. The plain medium model is cheaper still at $33 a day and 95.8%.

### The decision

Helpline's bar, set beforehand, was 97% at the production mix and a mean latency under one second. The cascade meets it; medium alone misses on accuracy; medium at high effort and the large model miss on latency. The team ships the cascade, adds a rule that any ticket mentioning a charge after a cancellation escalates (the T30 pattern), and logs the path of every ticket so the escalation rate can be watched. The scripted figures say the daily cost of this step falls from about $340 to about $50.

Two caveats. The single medium model came close with no extra machinery; had the bar been 95%, it would have been the right answer. And 40 tickets is a small sample: 37 against 35 correct is two tickets, enough to see how each design behaves and not enough to separate close options. Book 5 covers test-set size.

## Fallbacks across providers

A **fallback** is a second model that takes the request when the first cannot: the provider is down, you are rate limited, or the call times out. Routing and cascades exist to save money; a fallback exists to stay available. Chapter 14 covers timeouts, retries and when to trip a fallback. What belongs here is the model-choice side: a fallback model is a model you have chosen, so it needs the same testing as the primary.

`ch09/fallback.py` simulates an outage. The primary fails on calls 11 to 25, and a stand-in for a second provider's model takes over. It labels every ticket correctly, but it wraps its JSON in a code fence and writes `Order Status` where the primary writes `order_status`.

```python
def complete_with_fallback(models: list, prompt: str) -> tuple[Reply, int]:
    """Try each model in order. Returns the reply and the index of the model that answered."""
    last_error: Exception | None = None
    for i, model in enumerate(models):
        try:
            return model.complete(prompt, system=SYSTEM, max_tokens=1024), i
        except ProviderDown as error:
            last_error = error
    raise RuntimeError("every model failed") from last_error
```

```text
$ python -m ch09.fallback
primary: medium; fallback: a second provider's model; primary is down for calls 11-25

parser written for the primary   correct 20/40   served by fallback 15, of which usable 0
tolerant parser                  correct 35/40   served by fallback 15, of which usable 15
```

The fallback answered all 15 requests, and with the parser written for the primary none of the answers could be used. The feature was down during the outage in every way that matters, while the dashboard showed 40 successful model calls.

Before you rely on a fallback, run your test set through it with the production prompt and the production parsing code. Check what differs between providers: output format habits, structured-output and tool-calling support, context limits, refusal behaviour and data terms. Then send it a small share of real traffic every day, because a fallback that only runs during outages has usually stopped working by the time you need it.

## Open-weight models

An **open-weight model** is one whose trained parameters, the weights, are published for anyone to download and run. You can host it yourself, or call it through one of many hosting companies. The alternative, a closed model, can only be reached through its owner's API or that owner's cloud partners.

Teams choose one for data control (run it inside your own network and nothing leaves), for cost at high and steady volume, for stability (the weights cannot be retired by someone else's schedule), and for customisation through fine-tuning, which Book 7 covers.

What running one involves: graphics processors with enough memory, an inference server, capacity planning for peaks, monitoring and an on-call rota. An idle GPU still costs money, so self-hosting only wins when utilisation is high. Every model also has a licence, and some licences restrict commercial use.

The middle path is a hosted open model: someone else runs the hardware and charges per token. The tool walkthrough below does that. Treat an open-weight model as one more candidate and run the same test set on it. Book 7 covers serving, quantisation and fine-tuning.

## Pinning versions and planning for deprecation

A model identifier can be a snapshot or an alias. A snapshot names one fixed set of weights. An alias such as "latest" points at whatever the provider currently recommends, and the provider can move it. **Model version pinning** means your code names a snapshot, so the model changes only when you change the identifier.

Pin, always. With an alias, behaviour can change on a day when you deployed nothing. With a pinned version, a model change is a code change that goes through review and the test set.

Each provider has its own identifier scheme, so read their versioning page. Anthropic's overview page, for example, stated on 1 December 2026: "Every Claude model ID is a pinned snapshot, including the dateless IDs used from the 4.6 generation on."

Pinning does not let you stay forever. **Deprecation** is the provider's announcement that a model will be switched off on a stated date; after that date (retirement), requests fail. Anthropic's deprecations page (https://platform.claude.com/docs/en/about-claude/model-deprecations, checked 1 December 2026) describes four lifecycle states, active, legacy, deprecated and retired, commits to "at least 60 days' notice before retirement" for publicly released models, and says requests to a retired model fail with a 404 error. One row from its table on that date: `claude-opus-4-5-20251101`, deprecated on 23 November 2026, retiring on 22 January 2027. That is a model released about a year earlier. Plan on replacing every model you use roughly once a year, on someone else's timetable.

What makes that routine instead of an emergency:

- **One place that names models.** A small config maps each task to a model identifier. Nothing else in the codebase contains a model name.
- **The test set.** A migration is: change one identifier, run the test set, read the differences, adjust the prompt, ship. Without a test set a migration is a guess.
- **A calendar entry.** Record each model's retirement date next to its identifier and fail the build when one is near. Exercise 4 does this.
- **Re-tuning.** A new model version is a different model. Thresholds, examples and effort settings tuned on the old one need re-checking.

## A decision table by task type

Starting points, to be confirmed on your own test set.

| Task | Start with | Step down or up when |
| :-- | :-- | :-- |
| Classification, intent detection, routing | Small tier | Up for classes that need context or policy knowledge; consider a trained classifier at high volume (chapter 12) |
| Extraction from short, clean text into a schema | Small or medium | Up when fields need inference, or evidence quotes keep failing validation |
| Extraction from long or messy documents | Medium | Up for cross-references and tables; check context size first |
| Customer-facing chat with tools | Medium | Up when it picks wrong tools or mishandles multi-step requests; latency matters most here |
| Summarising | Medium | Down for short, uniform inputs; up when omissions are costly (clinical, legal) |
| Question answering over provided documents | Medium | Up when answers need several passages combined; chapter 10's checks apply at any tier |
| Multi-step reasoning, planning, code changes | Large, with effort set deliberately | Down only with a test set that contains the hard cases |
| Offline bulk work nobody is waiting for | Any tier through a batch API (chapter 8) | Latency is irrelevant, so choose on quality and price alone |
| High-volume, narrow, stable task with data that cannot leave | Small open-weight model, possibly fine-tuned | Only when volume justifies running it (Book 7) |

## Tool walkthrough: the Hugging Face Hub and Inference Providers

The Hugging Face Hub is a public registry of models, most of them open-weight. Inference Providers is Hugging Face's service for calling many of those models through one API, with the hosting done by partner companies. Together they let you add an open model to your shortlist without renting a GPU.

The code in this section was written from the Hugging Face documentation, checked on 1 December 2026, and was not executed for this book: calling the service needs an account token. The pages used were https://huggingface.co/docs/hub/model-cards, https://huggingface.co/docs/inference-providers/index, https://huggingface.co/docs/inference-providers/hub-api and https://huggingface.co/docs/inference-providers/pricing.

### Reading a model card

Every model on the Hub has a model card: the `README.md` in the model's repository, which the documentation describes as a Markdown file with a YAML metadata section at the top. Read it against the dimensions from the start of this chapter.

- **`license`**: can you use it commercially? A value of `other` with a `license_name` and `license_link` means a custom licence that someone has to read.
- **`pipeline_tag`**: the task type the model is built for, and the filter the Hub uses.
- **`language`**: the languages it was trained for. Helpline's Spanish ticket makes this relevant.
- **`base_model`**: whether this is an original model or a fine-tune, an adapter or a quantised copy of another one. The documentation says the Hub infers the relationship. A quantised copy is smaller and cheaper to run and may be less accurate than its base.
- **`new_version`**: a pointer to a successor, the Hub's equivalent of a deprecation notice.
- **The text**: the documentation says a card should describe intended uses and limitations, training data and evaluation results. Treat evaluation results on a card the way you treat any benchmark: a reason to shortlist, not a result on your task.

What the card does not tell you is who hosts the model and at what price, context length and speed. That is on the Inference Providers side.

### Finding out who serves a model

The `huggingface_hub` library can ask which providers serve a model. The model identifier below is the one used in the documentation's example, not a recommendation:

```python
from huggingface_hub import model_info

info = model_info("google/gemma-3-27b-it", expand="inferenceProviderMapping")
print(info.inference_provider_mapping)
# In the documentation's example this prints a dict keyed by provider name, each value an
# InferenceProviderMapping with status ('live' or 'staging'), provider_id and task.
```

The router also lists chat models at `https://router.huggingface.co/v1/models`. According to the documentation, each provider entry there may include `context_length`, `pricing` (input and output, in US dollars per million tokens), `supports_tools`, `supports_structured_output`, `first_token_latency_ms` and `throughput` in tokens per second. That is this chapter's dimension list, per host. The same weights can have a different context length and price on different hosts, so "which model" and "which host" are separate choices.

### Calling an open model through one API

The service exposes an endpoint compatible with the OpenAI chat completions API, so the OpenAI Python SDK works with a different base URL. This is the documentation's example with Helpline's prompt put in:

```python
import os
from openai import OpenAI

from ch09.tiers import SYSTEM

client = OpenAI(
    base_url="https://router.huggingface.co/v1",
    api_key=os.environ["HF_TOKEN"],  # a fine-grained token allowed to call Inference Providers
)

completion = client.chat.completions.create(
    model="deepseek-ai/DeepSeek-V4.1-Flash:fastest",
    messages=[
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": "I cancelled order A-6001 yesterday but my card was still charged today."},
    ],
)
print(completion.choices[0].message.content)
```

The suffix after the colon chooses the host. The documentation describes `:fastest` (highest throughput), `:cheapest` (lowest price), a provider's name to force that host, and a default that "balances price, speed and reliability". It also says a request "switches to another one automatically if it's down or rate limited". This endpoint covers chat completion only. The pricing page says usage is pay-as-you-go and that Hugging Face charges "the same rates as the provider, with no additional fees".

### How it maps to this chapter's code

To put an open model into the comparison, wrap the client in an object with the `complete` method that `Tier` expects, fill in the price from the model listing, and run `python -m ch09.routing` with it as the small or medium tier. The test set, the parser, the scoring, the router and the cascade do not change. That is the benefit of keeping the model behind one small interface: a new candidate costs one adapter.

One caution: a suffix such as `:fastest` can send identical requests to different hosts with different context limits. For production, name the provider, which is this platform's form of pinning.

Alternatives: OpenRouter is a similar single API across many hosted models, and the large cloud platforms (Amazon Bedrock, Google Vertex AI, Microsoft Foundry) each offer a catalogue of closed and open models under one account.

## Common mistakes

- **Choosing by leaderboard or by habit.** The team's favourite model, or this month's top score, goes into every feature without a test on the task.
- **Starting with the cheapest model.** Failures then mix "task too hard" with "prompt unclear", and you cannot tell which.
- **Testing only on routine inputs.** Tiers look identical, the small one ships, and the hard cases fail quietly. Put the hard cases in the set on purpose, then re-weight to the real mix when you compute cost.
- **Trusting stated confidence.** A cascade thresholded on the model's own confidence misses the confidently wrong answers. Combine it with validation and input rules, and measure what gets through.
- **A fallback that has never run.** Different output format, different limits, a parser that rejects everything.
- **Using an alias in production.** Behaviour changes without a deploy.
- **Building a router when one mid-tier model would do.** Every extra model is another prompt to maintain, another cache, another thing to migrate.

## Summary

Choosing a model starts with constraints: modalities, hosting, data terms and context size decide which models are candidates. Among the candidates you trade capability, price and speed, and you measure all three on your own test set. Prove the task with the most capable model, then step down tier by tier, and try the reasoning-effort dial on one model before combining several. Public benchmarks help you shortlist and no more. When one model is not enough, a router picks a model before the call and a cascade escalates after it; both depend on a detector (for "easy" or for "unsure") whose errors you need to count, and a cascade moves latency into the tail. Fallbacks to another provider need the same testing as the primary, through the real parsing code. Open-weight models are another candidate, with operational costs when you host them yourself. Pin versions, keep model names in one place, and expect to migrate about once a year, with the test set as the tool that makes the migration routine.

## Terms introduced

- **model selection**: deciding which model handles which task in an application, based on measurements of quality, cost and latency.
- **capability**: how difficult a task a model can perform correctly, which in practice means its score on your own test set.
- **model tier**: a size class within one provider's lineup (large, medium, small) that trades capability against price and speed.
- **routing**: choosing which model handles a request before the main model call, using a rule or a small classifier.
- **cascade**: sending a request to a small model first and escalating to a larger one only when the first result looks unreliable.
- **fallback**: a second model or provider that handles a request when the first one fails or is unavailable.
- **open-weight model**: a model whose trained parameters are published, so anyone can host it themselves or through a hosting company.
- **model version pinning**: naming a fixed model snapshot in your code so that the model changes only when you change the identifier.
- **deprecation**: a provider's announcement that a model will be switched off on a stated date, after which requests to it fail.
- **benchmark**: a public, fixed set of tasks with a scoring method, used to compare models.

## Interview questions

**1. How would you choose a model for a new feature?**
I would list the hard constraints first: input types, where it must be hosted, data terms and context size. Then I would build a test set of 30 to 100 real inputs with correct outputs, including the hard cases, and set a quality bar before running anything. I would run the most capable allowed model to check the task is possible with my prompt, then step down a tier at a time and pick the cheapest option that meets the bar, looking at cost per task and 95th-percentile latency as well as accuracy.

**2. Why start with the most capable model instead of the cheapest?**
Because a failure on the strongest model tells me something clear: the prompt, the context or the task definition is wrong. A failure on a small model is ambiguous, and I could waste days tuning a prompt around a limit a larger model does not have. Once the task works, stepping down is a quick, measurable experiment.

**3. What is the difference between a router and a cascade, and when would you use each?**
A router decides before any model call, from the request alone, so it adds almost no latency but can only be as good as its rule or classifier. A cascade calls the small model first and escalates when the result looks unreliable, so it can use evidence from the output, at the price of paying and waiting twice on escalated requests. I would route when I have a reliable signal up front, such as the feature or document size, and cascade when easy and hard requests look alike on the way in but the output can be checked.

**4. In a cascade, how do you know the small model is unsure?**
In order of trust: the output fails schema or enum validation, a code check on the content fails, two runs disagree, the token probability of the answer is low where the API exposes it, and last the model's own stated confidence. Stated confidence is the weakest because models are often confidently wrong. I would also add input rules that always escalate high-stakes cases, and I would measure on a labelled set how many wrong answers pass the detector.

**5. A cascade cut your average latency. Why might users still complain?**
Escalated requests wait for both models, so the 95th percentile can be worse than using the large model alone. If the escalated requests are the complicated ones, the slowest responses land on the users with the hardest problems. I would report the latency distribution, and if the tail matters I would use routing on an up-front signal for those cases or run the two calls in parallel for them.

**6. Why are public benchmark scores not enough to pick a model?**
The tasks differ from mine, the gaps at the top are within noise, scores depend on prompts, tools and effort settings that are not mine, and well-known benchmarks leak into training data. They also say nothing about price, latency or data terms. I use them to pick a few candidates and decide on my own test set.

**7. What do you need in place before relying on a fallback to another provider?**
The fallback has passed the same test set through the production prompt and the production parsing code, because output format, tool-calling behaviour and limits differ between providers. Its data terms and region are acceptable. It receives a small share of real traffic continuously so I know it works today, and the logs record which model served each request.

**8. Your provider announces that the model you use retires in two months. What do you do?**
If model names live in one config and there is a test set, it is routine: change the identifier to the recommended replacement, run the test set, read the differences, and adjust the prompt and any thresholds or effort settings tuned on the old model. Then roll out gradually while watching the production metrics. I would use the migration to re-run the tier comparison too, since the newer generation may let me use a cheaper tier.

## Exercises

Solutions are in `code/ch09/solutions/`. Run them from the `code/` folder.

1. **Sweep the threshold.** Run the cascade with confidence thresholds from 0 to above 1 and print, for each, the number of escalations, the number correct, the cost per 1,000 tickets and the 95th-percentile latency. Find the threshold at which the two confidently wrong tickets are caught, and what it costs. Solution: `python -m ch09.solutions.ex1_threshold_sweep`.

2. **Add a middle step.** Build a three-step cascade, small then medium then large, and compare it with the two-step version on accuracy, cost and tail latency. Solution: `python -m ch09.solutions.ex2_three_step_cascade`.

3. **Fix the router's keyword bug.** Change the rule so that `charge` no longer matches `charger`, then re-run the test set. Explain what happened to ticket T30. Solution: `python -m ch09.solutions.ex3_word_boundary_router`.

4. **Guard the model config.** Write a check that takes a dictionary of task-to-model entries, each with an identifier and a retirement date, and reports any identifier that is a floating alias and any model that retires within 90 days. Solution: `python -m ch09.solutions.ex4_pinned_ids`.
