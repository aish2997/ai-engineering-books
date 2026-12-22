# Chapter 1: How LLMs work, for builders

**What you will learn**

- What a language model does when you call it: predict one token, append it, repeat.
- What tokens are, how text is split into them, and why limits, prices and speed are all counted in tokens.
- What the context window is, where a model's knowledge comes from, and what it therefore cannot know.
- How sampling, temperature and top-p turn one prompt into many different outputs.
- Why a model states false things in the same fluent voice as true ones.
- What a model is missing (memory, your data, the ability to act) and which later chapter supplies each.

You can build on a model API without knowing how the model was trained. You cannot build something reliable without knowing what the model does when you call it, because the common surprises trace back to that mechanism: the answer that changes between two identical requests, the invented refund rule, the reply that stops mid-sentence, the bill that is larger than the estimate.

This chapter explains the mechanism at the level a builder needs, with no neural-network theory. To make the mechanics concrete, the code in `code/ch01/` builds a toy version of each piece in plain Python: a tokenizer, and a sampler that generates text from a small probability table written by hand. Nothing in it calls a real model until the tool walkthrough, where a small open model runs locally and shows the same behaviour with real numbers.

The running example is Helpline, a customer-support assistant for an online electronics shop. The shop's policy says standard shipping takes 3–5 business days and is free on orders over $50.

## What a language model does

A **large language model (LLM)** is a program that takes a piece of text and computes, for every piece of text that could come next, how likely it is to come next. That is the whole interface. Everything else is built from calling it repeatedly.

The pieces of text are called tokens, defined properly in the next section; for now read "token" as "word or part of a word". Given the text `Standard shipping takes`, a model produces something like this:

```text
' 3' 0.55    ' 5' 0.25    ' about' 0.12    ' 2' 0.08
```

A real model produces one number for every token in its vocabulary (49,152 of them for the small model in the tool walkthrough); four are shown here. This step is **next-token prediction**: text in, one probability per possible next token out.

To get a sentence instead of one token, you run a loop:

1. Give the model the text so far.
2. Get the probabilities for the next token.
3. Pick one token.
4. Append it to the text and go back to step 1.

The loop ends when the model picks a special end token, which means "the answer is finished", or when a limit you set on the number of generated tokens is reached. When you call a model API and get a paragraph back, the provider ran this loop a few hundred times on its servers.

Here is the loop in plain Python, from `ch01/sampler.py`. The "model" is a dictionary, `TABLE`, that maps a context to the probabilities of the next token:

```python
TABLE: dict[str, dict[str, float]] = {
    "<start>": {"Standard": 1.0},
    "Standard": {" shipping": 1.0},
    " shipping": {" takes": 0.75, " usually": 0.25},
    " usually": {" takes": 1.0},
    " takes": {" 3": 0.55, " 5": 0.25, " about": 0.12, " 2": 0.08},
    " 3": {"-5": 1.0},
    " 5": {"-7": 1.0},
    ...
    " days": {".": 0.70, ",": 0.30},
    ...
    " over": {" $50": 0.60, " $35": 0.40},
    ...
    ".": {END: 1.0},
}
```

```python
def generate(rng, temperature=1.0, top_p=1.0, max_tokens=40, table=TABLE) -> tuple[str, str]:
    """Generate one answer. Returns the text and why generation stopped."""
    context = "<start>"
    out: list[str] = []
    while len(out) < max_tokens:
        probs = apply_top_p(apply_temperature(table[context], temperature), top_p)
        token = sample_token(probs, rng)
        if token == END:
            return "".join(out), "end_turn"
        out.append(token)
        context = token  # a real model would see the whole text so far
    return "".join(out), "max_tokens"
```

The table simplifies in two ways. It covers one question only: "How long does standard shipping take?", asked without telling the model anything about the shop. And its context is only the previous token, where a real model uses all of the text so far. What the toy keeps is the part that matters here: the model's output is a probability distribution, and the text you receive is one path picked through a long series of such distributions.

Two properties follow directly from the loop, and you will meet both in production.

**Output is produced one token at a time, in order.** The model cannot go back and revise an earlier token. Each token it emits becomes part of the input for the next one. This is why output arrives progressively when you stream it (chapter 2), and why generation time grows with output length.

**The model does not look anything up.** The probabilities come from the model's internal numbers. No database is consulted and no document is opened unless you put that document in the input text yourself.

## Tokens

A **token** is the unit of text a model reads and writes. **Tokenisation** is the step that splits text into tokens before the model sees it, and joins tokens back into text afterwards. It is done by a separate, deterministic program called a tokenizer, which is fixed when the model is built.

Tokens are not words. A common word is usually one token. A rare word is several. Digits, punctuation and spaces are tokens too, and a word often carries its leading space with it, so `shipping` and ` shipping` are different tokens.

Tokenizers are learned from a large body of text by a simple procedure, and `ch01/tokenizer.py` implements a miniature of the most common one (byte-pair encoding): start with every character as its own piece, then repeatedly find the pair of neighbouring pieces that occurs most often and merge it into one new piece.

```python
def train(corpus: str, num_merges: int) -> list[tuple[str, str]]:
    """Learn `num_merges` merge rules, most frequent pair first."""
    words = Counter(split_words(corpus))
    split = {word: list(word) for word in words}  # every word starts as characters
    merges: list[tuple[str, str]] = []
    for _ in range(num_merges):
        pairs: Counter[tuple[str, str]] = Counter()
        for word, count in words.items():
            for pair in zip(split[word], split[word][1:]):
                pairs[pair] += count
        if not pairs:
            break
        # Ties are broken alphabetically so the result is the same on every run.
        best = min(pairs, key=lambda pair: (-pairs[pair], pair))
        merges.append(best)
        split = {word: merge(pieces, best) for word, pieces in split.items()}
    return merges
```

Trained on seven lines of Helpline policy text with 150 merges, it tokenises new sentences like this:

```text
$ python -m ch01.tokenizer
First 10 merges learned: ['in', 're', ' o', ' a', 'de', 'es', 'ing', ' i', 'hi', 've']
Vocabulary size: 196 pieces

chars tokens chars/4  text and its tokens
   42     12      10  Standard shipping takes 3-5 business days.
                       S | t | an | d | a | r | d |  shipping |  takes |  3-5 |  business |  days.
   29      7       7  Is shipping free on my order?
                       I | s |  shipping |  free |  on |  my |  order?
   32     20       8  My order A-1001 has not arrived.
                       M | y |  order |   | A | - | 1 | 0 | 0 | 1 |  h | a | s |   | n | o | t |  arrive | d | .
   30     22       7  Bezorging duurt 3-5 werkdagen.
                       B | e | z | o | r | g | ing |  d | u | u | r | t |  3-5 |  w | e | r | k | d | a | g | en | .
   27     21       6  The Zephyrus X14 overheats.
                       T | he |   | Z | e | p | h | y | r | us |   | X | 1 | 4 |  o | ver | he | a | t | s | .
```

The training text was tiny, so this tokenizer knows little; a real one is trained on vastly more text and has a far larger vocabulary. The pattern is the same at any size. Text that resembles the training text compresses into few tokens (` shipping`, ` business`). Text that does not is spelled out in small pieces: an order number, a product name, a sentence in Dutch.

### Why you count in tokens

Three things you care about are measured in tokens, not characters or words.

- **Limits.** The maximum input a model accepts and the maximum output it will produce are token counts.
- **Price.** Providers charge per token, with separate prices for input and output tokens. Chapter 2 computes the cost of a call; chapter 8 covers budgets.
- **Speed.** Output is generated token by token, so response time grows with output tokens.

You therefore need a way to go from text to a token count. Three levels of accuracy are available:

1. **A rule of thumb.** Google's documentation says that for Gemini models a token is about 4 characters and 100 tokens are about 60–80 English words (aistudio.google.com/docs/tokens, checked 1 December 2026). The book's helper `estimate_tokens` uses the same ratio: `len(text) // 4`. This is good enough for a first cost estimate on English prose.
2. **The provider's token-counting endpoint**, which returns the exact count for a request before you send it. Chapter 6 uses it.
3. **The usage numbers in every response**, which are what you are billed for. Chapter 2 reads them.

The rule of thumb fails in predictable directions. Identifiers, numbers, code, JSON and non-English text use more tokens per character than English prose, as the order-number and Dutch lines above show. It also varies by model, because each model family has its own tokenizer. Anthropic's model overview says that 1M tokens is roughly 555,000 words or 2.5 million characters on its current tokenizer, and that models before it fitted about 750,000 words in the same number of tokens (platform.claude.com/docs/en/about-claude/models/overview, checked 1 December 2026). That is 2.5 characters per token, not 4. The practical rule: estimate with a ratio while designing, and switch to measured counts from your chosen model before you commit to a budget.

## The context window

The **context window** is the maximum number of tokens a model can work with in one call: everything you send plus everything it generates. The input side holds your instructions, any documents, the conversation so far and the user's question. The output grows inside the same window as it is generated.

The window is the only thing the model sees. This is the single most useful sentence in the chapter, and most of this book is about its consequences. If a fact is not in the window and was not in the training data, the model does not have it. The shop's shipping policy, the customer's order, what the customer said two messages ago, today's date: each is available to the model only if your code put it in the request. The toy model above has a context of one token, which is why it can write "3-5" and then forget which question it was answering. Real windows are far larger, and the principle is unchanged.

Current windows are large. On 1 December 2026 the providers' documentation listed these figures:

| Model | Context window | Maximum output |
|---|---|---|
| Claude Opus 5.5, Sonnet 5.5, Haiku 5.5 (Anthropic) | 1M tokens | 128K tokens |
| GPT-6.2 Astra (OpenAI) | 1,050,000 tokens (maximum input 922,000) | 128,000 tokens |
| Gemini 4 Hydrogen (Google) | 1M tokens | 64K tokens by default |

Sources: platform.claude.com/docs/en/about-claude/models/overview, developers.openai.com/api/docs/models/gpt-6.2-astra, aistudio.google.com/docs/latest-model. These numbers change with every model release; look them up for the model you use.

With windows this large it is tempting to conclude that the limit no longer matters. It still does, for three reasons that later chapters develop. You pay for every input token on every call, so a full window is an expensive request. Larger inputs take longer to process. And answer quality tends to fall as the window fills with material that is not relevant to the question (chapter 6). The window is best treated as a budget you spend deliberately.

When a request exceeds the window, the API rejects it with an error; chapter 2 shows what that looks like. When the output reaches the output limit, generation stops where it is, mid-sentence if necessary.

## Where the knowledge comes from

A model's probabilities come from **training**: before release, the model was run over a very large collection of text, and its internal numbers (called parameters or weights) were adjusted, little by little, to make the actual next token in that text more probable. After training, the weights are frozen. Calling the model does not change them. The model does not learn from your requests.

Training has an end date. The **training cutoff** is the date after which the model has seen no data. Providers publish it: on 1 December 2026, Anthropic's overview listed a training data cutoff of June 2026 for its current models, and OpenAI listed a knowledge cutoff of 18 May 2026 for GPT-6.2 Astra (same sources as the table above).

From these two facts you can list what a model cannot know:

- **Anything after the cutoff.** A product launched last month, a price changed last week, yesterday's news.
- **Anything that was never public text.** Your shop's policy, your customers, your orders, your codebase, your internal documents.
- **Anything about the present moment.** The current date and time, the user's identity, the state of any system.

And one subtler point: what a model does "know" is not stored as retrievable records. Training compressed patterns from the text into the weights. Frequent, consistent facts are reproduced reliably. Rare or inconsistent ones are reproduced approximately, or replaced by something of the same shape. The model has no way to tell you which case applies.

For a builder, the conclusion is practical. Treat the model's built-in knowledge as general background: language, common sense, widely documented facts, how to reason through a task. Treat everything specific to your product as something you must supply in the context window. Helpline's assistant should answer shipping questions from the shop policy placed in its prompt, not from what online shops in general tend to say.

## Sampling: temperature and top-p

Step 3 of the loop was "pick one token". How the pick is made is called **sampling**, and it is the reason the same prompt gives different outputs.

The default is to draw a token at random in proportion to its probability. If ` 3` has probability 0.55, it is chosen 55% of the time, and ` 5` is chosen 25% of the time:

```python
def sample_token(probs: dict[str, float], rng: random.Random) -> str:
    """Draw one token: a token with probability 0.25 is drawn a quarter of the time."""
    tokens = list(probs)
    return rng.choices(tokens, weights=[probs[t] for t in tokens])[0]
```

Two settings reshape the distribution before the draw.

**Temperature** is a number that controls how strongly the draw favours the most likely tokens. At 1.0 the distribution is used as the model produced it. Below 1.0 it is sharpened: likely tokens become more likely. Above 1.0 it is flattened: unlikely tokens get more of a chance. At 0 the most likely token is always chosen, which is called greedy decoding.

```python
def apply_temperature(probs: dict[str, float], temperature: float) -> dict[str, float]:
    """Reshape a distribution. Below 1 sharpens it, above 1 flattens it."""
    if temperature == 0:  # the limit: all the probability on the most likely token
        best = max(probs, key=probs.get)
        return {token: float(token == best) for token in probs}
    scaled = {token: math.exp(math.log(p) / temperature) for token, p in probs.items() if p > 0}
    total = sum(scaled.values())
    return {token: value / total for token, value in scaled.items()}
```

The arithmetic is: take the logarithm of each probability, divide by the temperature, convert back, and rescale so the results add up to 1.

**Top-p** (also called nucleus sampling) removes the unlikely tail. Sort the tokens by probability, keep the most likely ones until their probabilities add up to at least `top_p`, discard the rest, and rescale:

```python
def apply_top_p(probs: dict[str, float], top_p: float) -> dict[str, float]:
    """Keep the most likely tokens whose probabilities add up to top_p; drop the rest."""
    kept: dict[str, float] = {}
    running = 0.0
    for token, p in sorted(probs.items(), key=lambda item: -item[1]):
        if p == 0:
            break
        kept[token] = p
        running += p
        if running >= top_p:
            break
    total = sum(kept.values())
    return {token: p / total for token, p in kept.items()}
```

Running the script shows both settings acting on one step, then on whole answers:

```text
$ python -m ch01.sampler
Next token after 'Standard shipping takes':
  as written       ' 3' 0.55  ' 5' 0.25  ' about' 0.12  ' 2' 0.08
  temperature 0.5  ' 3' 0.78  ' 5' 0.16  ' about' 0.04  ' 2' 0.02
  temperature 1.5  ' 3' 0.45  ' 5' 0.27  ' about' 0.16  ' 2' 0.12
  temperature 0.0  ' 3' 1.00  ' 5' 0.00  ' about' 0.00  ' 2' 0.00
  top_p 0.8        ' 3' 0.69  ' 5' 0.31

Three answers, temperature 1.0:
  [end_turn] Standard shipping takes 3-5 business days.
  [end_turn] Standard shipping takes 3-5 business days.
  [end_turn] Standard shipping usually takes about a week.

Three answers, temperature 0:
  [end_turn] Standard shipping takes 3-5 business days.
  [end_turn] Standard shipping takes 3-5 business days.
  [end_turn] Standard shipping takes 3-5 business days.

One answer, temperature 1.0, max_tokens 6:
  [max_tokens] Standard shipping takes 5-7 business
```

The last line shows the other way generation ends. With a limit of six tokens the loop stopped before the model reached its end token, and the text is cut off.

**Non-determinism** is the name for this property: the same input can produce different outputs. It is not a defect that a provider will fix. It is how the output is produced. An answer of 100 tokens is the result of 100 random draws, and a different draw at any step sends the rest of the answer down a different path, because every later step is conditioned on it.

### What you can and cannot control

The long-standing advice is "set temperature to 0 for consistency". You will see it in older code and hear it in interviews, and it is no longer generally available on the newest hosted models. As of 1 December 2026:

- Anthropic's API versioning page states that on API version `2026-10-21` the `temperature`, `top_p` and `top_k` request parameters are removed, and a request that sends any of them returns a 400 error on every model (platform.claude.com/docs/en/api/versioning).
- Google's documentation states that Gemini 4 and Gemini 3.6+ models ignore custom values for `temperature`, `top_p` and `top_k`, and tells you to remove them from requests (aistudio.google.com/docs/text-generation).
- OpenAI's Responses API reference still lists `temperature` (0 to 2, default 1) and `top_p`, describing lower temperature as making output "more focused and deterministic" (developers.openai.com/api/reference/resources/responses/methods/create). Whether a particular model accepts them is something to check for that model.

Open models that you run yourself still expose all of these settings, as the tool walkthrough shows.

The durable lesson is the mechanism. Outputs vary because they are sampled, and where a provider gives you no dial, you design for variation instead of trying to switch it off: ask for structured output and validate it (chapter 4), put the facts in the context so that the likely answers are the right ones (chapters 6 and 10), and test a prompt on a set of inputs, more than once, before trusting it (chapter 3). Even where temperature 0 is available it only makes the output repeatable. The next two sections show that repeatable and correct are different things.

## Case: Helpline runs one question 20 times

Helpline's team is building its first prototype. A developer sends the question "How long does standard shipping take?" to a model, with no other text in the request, and gets a reasonable answer. A colleague runs the same code and gets a different one. To find out what is going on, they run the question 20 times and tabulate the results.

The script `ch01/twenty_runs.py` reproduces the experiment with the toy table. The figures are the book's illustration, produced by a hand-written probability table and a fixed random seed. A real model's distribution is far richer, and the kinds of difference are the same.

```text
$ python -m ch01.twenty_runs
Question: How long does standard shipping take?

20 runs, temperature 1.0
   4 x  Standard shipping takes 3-5 business days, and is free on orders over $50.   <- days right, free-shipping right
   3 x  Standard shipping takes about a week.   <- days wrong (a week)
   3 x  Standard shipping takes 3-5 business days.   <- days right
   3 x  Standard shipping takes 5-7 business days.   <- days wrong (5-7)
   2 x  Standard shipping usually takes 3-5 business days.   <- days right
   1 x  Standard shipping usually takes 5-7 business days.   <- days wrong (5-7)
   1 x  Standard shipping usually takes 3-5 business days, and is free on orders over $50.   <- days right, free-shipping right
   1 x  Standard shipping takes 2-3 business days.   <- days wrong (2-3)
   1 x  Standard shipping takes 2-3 business days, and is free on orders over $35.   <- days wrong (2-3), free-shipping wrong ($35)
   1 x  Standard shipping takes 3-5 business days, and is free on orders over $35.   <- days right, free-shipping wrong ($35)
  distinct answers: 10; 10/20 runs contain no wrong fact
```

Twenty runs gave ten different answers, and half of the runs contain a wrong fact. Every difference has a cause in the mechanics.

**Differences in wording.** "takes" against "usually takes". After ` shipping` the table gives ` takes` 0.75 and ` usually` 0.25, so about a quarter of runs take the second path. Nothing is wrong with either. Wording variation is harmless to a human reader and fatal to code that compares strings, which is why chapter 4 has the model return structured data when code is the consumer.

**Differences in fact.** "3-5", "5-7", "2-3", "about a week". The model was never told this shop's policy, so the distribution after ` takes` reflects what shops in general say, and several delivery times are plausible. Sampling picks among them. The 3–5 answer is the most likely single value at 0.55, which means 45% of runs state something else.

**Differences in what is included.** Some answers add a free-shipping threshold and some do not, because after ` days` the table continues with `,` 30% of the time. When it does, the threshold is another draw between two plausible values, `$50` and `$35`. An answer that volunteers more makes more claims, and each claim is one more opportunity to be wrong.

**Errors compound.** An answer is right only if every factual draw in it is right. Exercise 3 enumerates every path through the table: the probability that one run contains no wrong fact is 0.484, even though the correct delivery time alone has probability 0.55.

The team then tries the two dials:

```text
20 runs, temperature 1.0, top_p 0.8
   6 x  Standard shipping takes 3-5 business days.   <- days right
   3 x  Standard shipping usually takes 3-5 business days.   <- days right
   3 x  Standard shipping takes 5-7 business days.   <- days wrong (5-7)
   2 x  Standard shipping takes 3-5 business days, and is free on orders over $50.   <- days right, free-shipping right
   2 x  Standard shipping takes 3-5 business days, and is free on orders over $35.   <- days right, free-shipping wrong ($35)
   1 x  Standard shipping takes 5-7 business days, and is free on orders over $50.   <- days wrong (5-7), free-shipping right
   1 x  Standard shipping usually takes 3-5 business days, and is free on orders over $50.   <- days right, free-shipping right
   1 x  Standard shipping usually takes 5-7 business days, and is free on orders over $35.   <- days wrong (5-7), free-shipping wrong ($35)
   1 x  Standard shipping takes 5-7 business days, and is free on orders over $35.   <- days wrong (5-7), free-shipping wrong ($35)
  distinct answers: 9; 12/20 runs contain no wrong fact

20 runs, temperature 0
  20 x  Standard shipping takes 3-5 business days.   <- days right
  distinct answers: 1; 20/20 runs contain no wrong fact
```

Top-p 0.8 removed the rarest options ("2-3", "about a week") and left the common wrong one, "5-7", in play. Temperature 0 gave the same answer 20 times, and here it happens to be the right one. The team is tempted to stop there. The next section is why they should not.

## Why models state false things fluently

Look again at the wrong answers above. "Standard shipping takes 5-7 business days." is grammatical, confident and exactly the kind of sentence a support page contains. Nothing in its form distinguishes it from the right answer, because both came out of the same process: a series of likely next tokens. The model was trained to produce probable text. Probable text is usually true where the training data was abundant and consistent, and there is no step in the loop that checks.

A **hallucination** is model output that states something false or unsupported as if it were fact. The term suggests a malfunction, but it is the normal mechanism operating where the likely continuation and the true one differ. For "the capital of France is", they coincide. For "this shop's restocking fee is", the model has only the general pattern of what restocking fees look like.

The second half of `twenty_runs.py` asks exactly that question. The shop's real fee for opened items is 15%. In the toy table, 10% is slightly more likely:

```text
Question: What is the restocking fee for an opened item?

20 runs, temperature 1.0
   7 x  Opened items have a 15% restocking fee.   <- right
   7 x  Opened items have a 10% restocking fee.   <- wrong
   6 x  Opened items have a 20% restocking fee.   <- wrong

20 runs, temperature 0
  20 x  Opened items have a 10% restocking fee.   <- wrong
```

At temperature 0 the answer is perfectly consistent and wrong every time. Removing randomness made the model repeat its most likely answer; it did nothing to make the most likely answer true. A consistent wrong answer is arguably worse than a varying one, because variation is at least a visible signal that the model is guessing.

Three practical consequences:

- **Fluency carries no information about correctness.** Do not read a confident tone as evidence, and do not let your users do so either.
- **The risk is highest where the model must be specific and has nothing to go on**: names, numbers, dates, quotations, citations, identifiers, the details of your own business.
- **The fix is to change the distribution, not the sampler.** Put the true fact in the context window and the right continuation becomes the overwhelmingly likely one. That technique is called grounding; chapter 2 applies it for the first time by placing the shop policy in the prompt, and chapter 10 covers it in depth, together with ways to check the output.

## Model tiers

Providers sell several models at once, and they arrange them in tiers. A **model tier** is a position in a provider's line-up that trades capability against price and speed. Larger models have more parameters; they handle harder reasoning, longer tasks and more ambiguous instructions, and they cost more and respond more slowly. Smaller models are cheaper and faster, and good enough for a large share of ordinary work.

Anthropic's line-up on 1 December 2026, as one concrete example (platform.claude.com/docs/en/about-claude/models/overview):

| Model | Described as | Latency | Price per million tokens (input / output) |
|---|---|---|---|
| Claude Opus 5.5 | for long-running agentic coding and knowledge work | Moderate | $4 / $20 |
| Claude Sonnet 5.5 | the best combination of speed and intelligence | Fast | $2 / $10 |
| Claude Haiku 5.5 | for high-volume, latency-sensitive tasks such as classification, extraction and routing | Fastest | from $0.10 / $0.50 |

The other providers follow the same pattern under different names. OpenAI's model page presents GPT-6.2 Astra as the flagship, GPT-6.2 Sol to balance intelligence and cost, and GPT-6 Luna for cost-sensitive, high-volume workloads. Google lists Gemini 4 Carbon and Neon for deep reasoning, Gemini 4 Hydrogen for fast everyday work, and Gemini 3.5 Flash-Lite as the fastest and cheapest (developers.openai.com/api/docs/models and aistudio.google.com/docs/latest-model, same date).

The names and prices will be different by the time you read this. The shape is stable: between the top and bottom tier of one provider there is roughly a 40-fold price difference in the table above, which is large enough that choosing the tier per task is one of the main cost decisions in an LLM product. Chapter 9 is about making that choice with evidence. Until then, the book's examples use one capable model for everything, which is also the sensible way to start a real project: first find out whether the task can be done at all, then find the cheapest model that still does it.

## Reasoning models

A **reasoning model** (also called a thinking model) is a model that generates intermediate text, working through the problem, before it generates the answer you see. Mechanically it is the same loop: the reasoning is more tokens, produced one at a time, and the final answer is conditioned on them, which helps on multi-step problems for the same reason that writing out your working helps you. The cost is that reasoning tokens are output tokens. They take time, they count against the output limit, and you are billed for them even when the provider returns only a summary of the reasoning or nothing at all. On the current hosted models this is the normal mode: Anthropic's overview lists thinking as "Adaptive (always on)" for Claude Opus 5.5, and all three providers expose an effort or thinking-level setting that controls how much reasoning the model does (same sources, 1 December 2026). That setting has become the main dial you are given, in place of the sampling parameters. Chapter 9 treats it as part of model choice.

## What a model is not

Everything above describes a function from text to text, with frozen knowledge and a bounded window. It helps to list what that function lacks, because each gap is filled by engineering that you do, and each later chapter is about one of them.

| A model on its own… | So… | Supplied by |
|---|---|---|
| has no memory between calls | every request must carry everything it needs, including the conversation so far | chapter 2 (resending the conversation), chapter 7 (long conversations) |
| has no access to your data | your code must put the relevant data into the context window | chapter 6 (context engineering), Book 3 (retrieval) |
| cannot act | it can only write text; your code decides whether to run anything | chapter 5 (tool calling), Book 4 (agents) |
| does not check its claims | you ground it in sources and verify the output | chapter 10 (grounding) |
| returns free text, differently each time | you ask for a defined shape and validate it | chapter 3 (prompt design), chapter 4 (structured outputs) |
| does not know its own limits | you handle cut-off, refused and failed calls | chapter 2 (stop reasons), chapter 14 (failure modes) |

A chat product that remembers your conversation, searches the web and runs code is a model plus this surrounding software. Building that software is the AI Engineer's job.

## Tool walkthrough: Hugging Face

Hugging Face is a hub of open models and a set of Python libraries for running them. Its `transformers` library loads a model and its tokenizer by name. Running a small one locally is the quickest way to see that the toy code in this chapter matches what real models do. It replaces two parts of the plain-Python version: `ch01/tokenizer.py` becomes a real trained tokenizer, and the hand-written `TABLE` becomes a neural network that computes the probabilities for any text.

This walkthrough was executed for this book on 1 December 2026 with `transformers` 5.25.0, `tokenizers` 0.23.3 and `torch` 2.15.0 on a laptop CPU, and again on 11 December with `transformers` 5.27.0, with identical output. The calls follow the library's text-generation guide (huggingface.co/docs/transformers/main/en/llm_tutorial, checked the same day). The model is `HuggingFaceTB/SmolLM2-135M`, a 135-million-parameter open model, small enough to download (about 270 MB) and run without a GPU. It is far smaller than the hosted models in the tier table, and its answers show it. Install the packages in `code/ch01/requirements.txt` in a virtual environment first.

Loading takes two lines:

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("HuggingFaceTB/SmolLM2-135M")
model = AutoModelForCausalLM.from_pretrained("HuggingFaceTB/SmolLM2-135M")
```

**The tokenizer.** Calling the tokenizer on a string returns token ids, the integers the model actually receives; `decode` turns ids back into text.

```python
ids = tokenizer(text)["input_ids"]
print(" | ".join(tokenizer.decode([i]) for i in ids))
```

```text
$ python -m ch01.hf_next_token
HuggingFaceTB/SmolLM2-135M: 135M parameters, vocabulary of 49,152 tokens

42 chars -> 10 tokens: Standard |  shipping |  takes |   | 3 | - | 5 |  business |  days | .
   ids: [23013, 12497, 2933, 216, 35, 29, 37, 1861, 2009, 30]
32 chars -> 12 tokens: My |  order |  A | - | 1 | 0 | 0 | 1 |  has |  not |  arrived | .
   ids: [5965, 1686, 330, 29, 33, 32, 32, 33, 553, 441, 6612, 30]
30 chars -> 15 tokens: Be | z | org | ing |  du | urt |   | 3 | - | 5 |  w | erk | d | agen | .
   ids: [6077, 106, 2295, 274, 5766, 3874, 216, 35, 29, 37, 267, 15366, 84, 9767, 30]
```

The English sentence comes to 4.2 characters per token, the sentence with an order number to 2.7, and the Dutch sentence to 2.0. Common words are single tokens with their leading space; the order number is one token per character.

**One step of prediction.** Calling the model on the token ids returns a score (called a logit) for every vocabulary token at every position. The scores at the last position are the prediction for the next token, and `softmax` turns scores into probabilities. Dividing the scores by a temperature first is the same operation as `apply_temperature` above.

```python
inputs = tokenizer("Standard shipping usually takes", return_tensors="pt")
with torch.no_grad():
    logits = model(**inputs).logits[0, -1]  # one score per vocabulary token, for the next position
probs = torch.softmax(logits / temperature, dim=-1)
```

```text
Next token after 'Standard shipping usually takes' (49,152 scores):
  temperature 1.0: ' ' 0.27  ' place' 0.13  ' about' 0.13  ' between' 0.05  ' a' 0.05
  temperature 0.5: ' ' 0.62  ' place' 0.14  ' about' 0.14  ' between' 0.02  ' a' 0.02
  temperature 1.5: ' ' 0.10  ' place' 0.06  ' about' 0.06  ' between' 0.03  ' a' 0.03
```

The most likely next token is a space, which this tokenizer emits before a number. The second is ` place`: the model gives real weight to the reading "shipping usually takes place". At temperature 0.5 the top token rises from 0.27 to 0.62. At 1.5 the top five together hold only about 0.28, with the rest spread over the other 49,147 tokens.

**The loop.** `model.generate` runs the predict-pick-append loop. `do_sample=False` is greedy decoding; `do_sample=True` samples, with `temperature` and `top_p` applied as in this chapter; `max_new_tokens` is the output limit.

```python
output = model.generate(**inputs, max_new_tokens=12, do_sample=True, temperature=0.7, top_p=0.9,
                        pad_token_id=tokenizer.eos_token_id)
```

```text
Greedy (do_sample=False), twice:
  ...  10-14 days.  The shipping
  ...  10-14 days.  The shipping
Sampling, temperature 0.7, top_p 0.9, three times:
  ...  3-6 months.  Some companies will ship
  ...  5-10 days, and the average price is
  ...  place on a ship that is on the open ocean. Ships
Sampling, temperature 1.5, top_p 0.9, three times:
  ...  four weeks.   2. The cargo is delivered to an
  ...  5-10 years, and often up to 
  ...  place during the initial hours of November – April with an initial
```

Every behaviour from the case is here with a real model. Greedy decoding repeats itself exactly and says 10–14 days, which is not the shop's policy. Sampling gives a different continuation every time, including "3-6 months" and "5-10 years", each delivered as fluently as the others. Every run ends mid-sentence because the 12-token limit was reached. The sampled lines above came from a fixed seed (`torch.manual_seed(0)`) on one machine; yours may differ.

What the library adds over the toy code is the actual model: probabilities for any text, from a network with learned weights. From chapter 2 on, the model is a hosted one behind an HTTP API, and the provider runs the tokenizer and the loop for you. Alternatives for running open models locally include Ollama and llama.cpp; chapter 9 returns to open models and Book 7 covers running them yourself.

## Common mistakes

- **Treating the model as a database.** Asking for a specific fact about your own business with nothing in the context, and trusting the answer because it sounds right. Specific facts must be supplied.
- **Testing a prompt once.** One good output is one sample from a distribution. Run it several times and on several inputs before drawing a conclusion.
- **Believing temperature 0 means correct.** It means repeatable where it is available, and on several current hosted models it is not available at all.
- **Estimating tokens from English prose and applying the ratio to everything.** JSON, code, identifiers and other languages use more tokens per character, and tokenizers differ between model families.
- **Forgetting that output shares the window and has its own limit.** A reply that ends mid-sentence usually hit the output limit; with reasoning models, the reasoning consumed part of it.
- **Assuming the model knows the date, the user or the previous request.** It knows what is in this request and what was in its training data.
- **Filling the window because it is large.** Every token is paid for on every call, and irrelevant material makes answers worse.
- **Reading confidence as evidence.** Tone is produced by the same process as content and tells you nothing about truth.

## Summary

A language model computes a probability for every possible next token, given the text so far. Text is generated by picking a token, appending it and repeating until an end token or a limit. Tokens are the pieces a tokenizer splits text into; limits, prices and speed are counted in them, and the number of tokens per character depends on the text and the model. The context window is the model's entire view of your task: whatever is not in it, and was not in the training data before the cutoff, does not exist for the model. The pick at each step is sampled, so the same prompt gives different outputs; temperature and top-p reshape the distribution, and several current hosted models no longer let you set them. Because the model produces likely text and nothing checks it, false statements come out as fluently as true ones, and making output repeatable does not make it right. A model on its own has no memory, no access to your data and no ability to act. The rest of this book is about the software that supplies those, starting with the call itself in chapter 2.

## Terms introduced

- **LLM**: a large language model, a program that computes how likely each possible next token is, given the text so far.
- **token**: the unit of text a model reads and writes, usually a word or a piece of a word.
- **tokenisation**: splitting text into tokens before the model sees it, and joining tokens back into text afterwards.
- **context window**: the maximum number of tokens, input and output together, that a model can work with in one call.
- **next-token prediction**: the single operation a language model performs, producing a probability for every token that could come next.
- **training cutoff**: the date after which a model has seen no data.
- **sampling**: choosing the next token by a random draw from the model's probability distribution.
- **temperature**: a setting that sharpens (below 1) or flattens (above 1) the distribution before the draw; 0 always picks the most likely token.
- **top-p**: a setting that restricts the draw to the most likely tokens whose probabilities add up to p.
- **non-determinism**: the property that the same input can produce different outputs.
- **hallucination**: model output that states something false or unsupported as if it were fact.
- **reasoning model**: a model that generates intermediate reasoning tokens before its visible answer.
- **model tier**: a position in a provider's line-up that trades capability against price and speed.

## Interview questions

**1. Explain what happens between sending a prompt and receiving a completion.**
The text is split into tokens. The model computes a probability for every token in its vocabulary as the next one, one token is picked by sampling, it is appended to the input, and the process repeats. It stops when the model emits an end token or the output limit is reached, and the tokens are joined back into text. Nothing is looked up; the probabilities come from weights fixed at training time and from the tokens in the context window.

**2. We send the same prompt twice and get two different answers. Why, and what would you do about it?**
Each token is a random draw from a distribution, and an early difference changes everything after it. Where the API allows it, lowering temperature narrows the variation, though several current hosted models no longer accept sampling parameters. The more robust approach is to design for variation: constrain the output to a schema and validate it, put the needed facts in the context so the likely answers are the correct ones, and evaluate on a test set with repeated runs.

**3. What do temperature and top-p do?**
Temperature rescales the distribution before sampling: below 1 it concentrates probability on the likely tokens, above 1 it spreads it out, and at 0 the most likely token is always chosen. Top-p cuts off the tail: only the most likely tokens whose cumulative probability reaches p stay eligible. Both change how varied the output is. Neither changes what the model considers most likely, so neither fixes a wrong answer.

**4. Why do LLMs hallucinate, and does temperature 0 solve it?**
The model generates probable text and has no step that checks truth. When it lacks the specific fact, the probable continuation is something of the right shape: a plausible number, name or citation. Temperature 0 makes the model return its single most likely answer every time; if that answer is wrong, it is now consistently wrong. The fix is to supply the facts in the context and verify the output against them.

**5. What is a token, and why does it matter for cost?**
A token is the unit the model processes, typically a word piece; English prose averages roughly four characters per token on many tokenizers, and code, identifiers and other languages use more tokens per character. Input and output are billed per token at different prices, limits are set in tokens, and generation time grows with output tokens. So cost estimates start from token counts, measured with the provider's counter or read from the usage in responses.

**6. What is the context window, and what happens when you exceed it?**
It is the total number of tokens the model can handle in one call, covering the input and the generated output. It is everything the model knows about the current task. A request larger than the window is rejected with an error, and output that reaches the output limit is cut off. In a long conversation the application has to decide what to keep, drop or summarise.

**7. A model released this year does not know about our product launch last month. Why, and how do you handle it?**
Its weights were frozen at a training cutoff and calling it does not update them. Anything after the cutoff, and anything that was never public, is unknown to it. You handle it by supplying the information at request time: in the prompt directly, or by retrieving the relevant documents and placing them in the context.

**8. When would you choose a small model over a large one?**
When the task is well-defined and the small model meets the quality bar on your test set: classification, routing, simple extraction, short answers from supplied context. Small models are much cheaper and faster, which matters at high volume or when a user is waiting. I would establish that the task works with a capable model first, then try smaller tiers against the same test cases.

## Exercises

Solutions are in `code/ch01/solutions/`; run each from the `code/` folder, for example `python -m ch01.solutions.ex1_temperature_sweep`.

1. **Temperature sweep.** Using `generate` from `ch01/sampler.py`, run the shipping question 500 times at temperatures 0, 0.3, 0.7, 1.0, 1.5 and 2.0. For each, report the number of distinct answers and the share that say "3-5". At which temperature does a wrong answer become the most common one? (`ex1_temperature_sweep.py`)
2. **Top-k.** Implement `apply_top_k(probs, k)`, which keeps the `k` most likely tokens. Compare it with `apply_top_p` on three contexts from the table and explain when they keep different sets. (`ex2_top_k.py`)
3. **Exact probabilities.** Walk every path through `TABLE` and compute the probability of each complete answer. What is the probability that an answer contains no wrong fact, and that 20 runs in a row contain none? (`ex3_answer_probabilities.py`)
4. **Characters per token.** Train the toy tokenizer with 0, 50, 150 and 400 merges and tokenise four texts: a sentence from the training text, a new English sentence, a list of order ids and a Dutch sentence. Report characters per token for each, and compare with the `len(text) // 4` estimate. (`ex4_token_counts.py`)
