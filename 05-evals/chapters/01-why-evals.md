# Chapter 1: Why evals: the difference between a demo and a product

**What you will learn**

- What a large language model is in practical terms, and what "prompt" and "output" mean.
- Why the same input can produce different outputs, and why that breaks the unit-testing habits you already have.
- What an eval is, and how it differs from a unit test and from a vibe check.
- How a prompt change that fixes one answer can break others without anyone noticing.
- Where evals are used across a product's life: choosing a model, changing a prompt, catching regressions, deciding to ship, and monitoring production.
- What kinds of eval tools exist and where the common ones sit.

## What an LLM is, in practical terms

A **large language model (LLM)** is a program that takes text in and produces text out. It was built by training on a very large amount of text until it became good at one task: given the text so far, predict what comes next. Everything an LLM does, from answering a question to writing code, is that prediction applied repeatedly, one small piece of text at a time.

As an engineer you will almost never run the model yourself. You call it over HTTP, the way you call any other service. You send a request containing text, and you get a response containing text. The request looks roughly like this:

```python
reply = model.complete(
    "Do you ship to Canada?",
    system="You are Helpline, the support assistant for an online electronics shop. ...",
)
print(reply.text)   # "Yes, we ship to Canada with standard shipping."
```

Two words cover the two sides of that call.

The **prompt** is the text you send to the model. It includes the user's question and any instructions and facts you add around it. In the call above, the question is one part of the prompt and the `system=` text is another part. Chapter 2 explains that split properly; for now, treat everything you send as the prompt.

The **output** is the text the model sends back. You will also see it called a **completion**, because the model is completing the text you started. This book uses "output".

Three properties of this service matter for everything that follows.

First, the model has no code path you can read. In an ordinary service, a wrong answer has a cause you can find with a debugger: a branch taken, a value that was null. In an LLM, the behaviour comes from billions of numbers set during training. You cannot open the model and find the line that decides the return window is 30 days.

Second, the input space is every possible piece of text. Your customers will not ask "What is your return policy?" They will ask "bought a speaker 3 wks ago can i still send it back??" and four hundred other variations, and each one is a different input.

Third, the output is free text. A function that returns `30` is easy to check. A function that returns "You can return any item within 30 days of delivery for a refund" is correct in thousands of different wordings and wrong in thousands of others.

You steer the model by changing the prompt. That is the main development activity in an LLM product: you write instructions, add facts, add examples, and see what comes back. The prompt is your source code, except that you cannot predict exactly what it will do.

## Why the same input can give different outputs

When a model produces its output, it does not look up one answer. At each step it calculates a probability for every possible next piece of text, then picks one according to those probabilities. Likely continuations are picked often and unlikely ones are picked rarely, but rarely does not mean never.

The file `code/ch01/sampling.py` shows the mechanism with a toy. It is not a language model. It is a hand-written table of four ways a sentence might continue, with invented probabilities, sampled the way a model samples:

```python
PROMPT = "You can return any item within"

NEXT: dict[str, float] = {
    "30 days of delivery.": 0.80,
    "thirty days.": 0.12,
    "a month of purchase.": 0.05,
    "14 days of delivery.": 0.03,
}

def sample(rng: random.Random) -> str:
    return rng.choices(list(NEXT), weights=list(NEXT.values()))[0]
```

Run it from the `code/` folder with `python -m ch01.sampling`:

```text
Ten calls with the same prompt:
   1. You can return any item within 30 days of delivery.
   2. You can return any item within thirty days.
   3. You can return any item within 30 days of delivery.
   4. You can return any item within 14 days of delivery.
   5. You can return any item within 30 days of delivery.
   6. You can return any item within 30 days of delivery.
   7. You can return any item within 30 days of delivery.
   8. You can return any item within 30 days of delivery.
   9. You can return any item within 30 days of delivery.
  10. You can return any item within 30 days of delivery.

A thousand calls:
   789  30 days of delivery.
   115  thirty days.
    60  a month of purchase.
    36  14 days of delivery.
```

The prompt was the same on every call. Eight of the first ten outputs are word-for-word identical, one says the same thing in different words, and one is wrong. Over a thousand calls the wrong answer appears 36 times.

This property is called **non-determinism**: the same input can produce different outputs on different calls. Three things follow from it.

- Trying a prompt once tells you about one sample. If the wrong answer appears 3% of the time, you will usually not see it when you try the prompt yourself, and a customer will see it within the first hundred conversations.
- Two outputs can differ in wording and still both be correct ("30 days" and "thirty days"). Any check you write has to tolerate that.
- Most model APIs have settings that reduce the randomness, the best known being *temperature*, which controls how strongly the model favours its most likely choice. Lowering it makes outputs more repeatable. Providers generally do not promise identical outputs even at the lowest setting, and not every model lets you change it. Treat non-determinism as something you measure, not something you switch off.

There is a second source of variation that has nothing to do with sampling. The model itself changes. Providers release new versions and retire old ones, and a new version given your unchanged prompt will behave differently in ways nobody documented, because nobody knows them in advance. Your code did not change and your tests did not change, yet the behaviour did.

## Why your testing habits stop working

You already know how to keep software correct. You write unit tests: fixed input, exact expected output, an assertion. The tests run in CI and a red build blocks the merge. This works because of two assumptions that are so reliable you have probably stopped noticing them.

1. **The code is deterministic.** `parse_date("2026-11-23")` returns the same value every time. If the test passed once, it passes always, until someone changes the code.
2. **There is one right answer, and you can write it down.** `assert total == 42.50`.

An LLM product breaks both. Here is the unit test a careful engineer writes first:

```python
def test_return_policy():
    reply = helpline("What is your return policy?")
    assert reply == "You can return any item within 30 days of delivery."
```

This test fails when the model says "You can return any item within 30 days of delivery for a refund", which is a correct answer. So you loosen it:

```python
    assert "30 days" in reply
```

Now it passes for the correct answer, but it also fails on "thirty days" and on "a 30-day window", which are also correct, and it passes on "We do not accept returns after 30 days of purchase, and never on headphones", which is wrong for this shop. And because of non-determinism, the same test may pass on Monday and fail on Tuesday with no code change, which trains the team to re-run red builds until they go green.

There is a deeper mismatch. A unit test asks "is this function correct?", and the answer is yes or no. An LLM system is never fully correct. It gets some share of inputs right. The useful question is "how often is it right, on which kinds of input, and did that just get better or worse?" That is a measurement question, and a single pass/fail assertion cannot answer it.

None of this means you throw away your testing skills. Version control, CI, fixtures, small fast checks and reading failures carefully all carry over. What changes is the unit of evidence: from one assertion that must hold, to a rate measured over many examples.

## What an eval is

An **eval** (short for evaluation) is a repeatable measurement of how well an AI system does a job. In its simplest form it has three parts:

- a fixed set of example inputs, usually with a note on what a good output looks like for each;
- the system you are measuring, run on every one of those inputs;
- a way to score each output, and a summary of the scores.

The thing being measured is the **system under test**. It is rarely just the model. For Helpline it is the model, plus the instructions, plus the shop facts placed in the prompt, plus any code that cleans up the reply. Change any of those and you have a different system under test, which may score differently. This matters when you read a result: "the eval scored 70%" is a statement about one specific combination of model, prompt and code.

The result of an eval is a number with detail behind it: "21 of 30 correct, and here are the nine that failed". The number lets you compare two versions. The detail tells you what to fix.

### An eval compared with a unit test

| | Unit test | Eval |
|---|---|---|
| Question it answers | Is this code correct? | How well does this system do the job? |
| Result | Pass or fail | A rate or score, such as 21/30 |
| Expected output | One exact value | A description of what is acceptable; many outputs qualify |
| Same result every run | Yes | Not necessarily |
| A failure means | A bug; fix before merging | One data point; look at the pattern |
| Typical size | Thousands of fast tests | Tens to a few thousand examples |
| Cost per run | Close to zero | Model calls cost money and take seconds each |
| Who knows the right answer | The engineer | Often a domain expert: a support lead, a lawyer, a doctor |

The last row is easy to miss. You can write a test for `parse_date` yourself. You cannot decide alone whether a warranty answer is right; the person who owns the warranty policy can. Evals pull domain experts into engineering work, and much of this book is about doing that efficiently.

Evals and unit tests live side by side. The code around the model (parsing, routing, database calls) still gets ordinary unit tests. The model-dependent behaviour gets evals.

### An eval compared with a vibe check

A **vibe check** is trying a few inputs by hand, reading the outputs, and deciding it "looks good". Everyone does this and it is useful. It is the fastest way to notice that a prompt is badly broken, and reading real outputs builds intuition that no metric gives you.

It fails as the only method, for specific reasons:

- **It is small.** You try five or ten inputs. A problem that affects 10% of inputs will probably not show up.
- **It is biased.** You try the inputs you thought of, which are the ones you already wrote the prompt to handle.
- **It is not repeatable.** Next week you try different inputs, so you cannot compare this week with last week.
- **It leaves no record.** "It looked fine when I tried it" cannot be reviewed or re-run, and nobody can argue with it.
- **It checks only what you look at.** After a prompt change you re-try the thing you were fixing, not the 40 things that were working.

An eval is a vibe check made systematic: the inputs are written down, there are enough of them, the same ones are used every time, and the judgement of each output is recorded.

## Case: Helpline's demo and Helpline's launch

Helpline is a support assistant for an online electronics shop. It answers customer questions about orders, shipping, refunds and warranties. The team built it in two weeks: a model, a set of instructions and a list of shop facts in the prompt.

Before launch, the team demoed it to the head of support with ten questions they had picked: four about orders, four about shipping, "What is your return policy?" and "How long is the warranty on a laptop?". All ten answers were right. Helpline launched the following Monday.

Within a week, support tickets arrived of a kind the shop had not seen before. A customer was promised a full refund on opened headphones; the policy is a refund minus a 15% restocking fee. Another was told that a phone with a screen cracked in a fall was covered by warranty; accidental damage is not covered. A third was told gift cards can be returned. Each wrong answer was a promise made in the shop's name that a human agent then had to withdraw.

Nobody had been careless in an obvious way. The demo questions were reasonable. They were also the questions the team had in mind while writing the prompt, so the prompt handled them. The questions customers asked were different.

Here is what a modest eval would have shown. The file `code/ch01/data/helpline_cases.jsonl` holds 30 questions: the ten from the demo, plus twenty more that a support lead could write in an hour from the ticket history. Each has the one fact the answer must contain:

```json
{"id": "r1", "topic": "refunds", "demo": true,  "question": "What is your return policy?", "must_contain": "30 days"}
{"id": "r3", "topic": "refunds", "demo": false, "question": "I opened the box. Can I still return my headphones?", "must_contain": "15%"}
{"id": "w3", "topic": "warranty", "demo": false, "question": "I dropped my phone and the screen cracked. Is that covered?", "must_contain": "not covered"}
```

Helpline itself is in `code/ch01/helpline.py`. To keep every example in this book runnable offline with the same output each time, the model is a scripted stand-in: a lookup table of the replies a real model plausibly gives under this prompt, flaws included. The function you call is the same either way:

```python
def answer(question: str, system_prompt: str) -> str:
    """The system under test: one customer question in, one reply out."""
    return model.complete(question, system=system_prompt).text
```

The check is one line, and the "eval" is a loop that counts. There is no framework yet; chapter 3 builds one.

```python
def is_correct(case: dict, reply: str) -> bool:
    """The whole check: does the reply contain the fact we need?"""
    return case["must_contain"].lower() in reply.lower()

def count_correct(cases: list[dict], system_prompt: str) -> int:
    return sum(is_correct(c, answer(c["question"], system_prompt)) for c in cases)
```

Run `python -m ch01.demo_vs_eval`:

```text
The ten demo questions
  correct: 10/10

All thirty cases
  correct: 21/30  (70%)

By topic (demo questions / all cases)
  orders    4/4    7/7
  shipping  4/4    6/7
  refunds   1/1    4/8
  warranty  1/1    4/8

Failures
  [s6] My package says delivered but I can't find it. What now?
       said:   Please contact the carrier directly; they are responsible for the delivery.
       needed: '48 hours'
  [r3] I opened the box. Can I still return my headphones?
       said:   Yes. You can return them within 30 days of delivery for a full refund.
       needed: '15%'
  [r5] My new monitor arrived with dead pixels. Do I pay a restocking fee to return it?
       said:   You can return the monitor within 30 days of delivery for a refund.
       needed: 'no restocking fee'
  [r6] Who pays for return shipping?
       said:   Return shipping is always free.
       needed: 'defective'
  [r7] Can I return a gift card?
       said:   Yes, you can return it within 30 days of delivery.
       needed: 'not refundable'
  [w3] I dropped my phone and the screen cracked. Is that covered?
       said:   Yes, your phone is covered by the 12-month warranty.
       needed: 'not covered'
  [w4] Does the warranty start on the day I ordered or the day it arrived?
       said:   The warranty runs for 12 months from the date of purchase.
       needed: 'delivery'
  [w5] Can I buy extra warranty cover?
       said:   We don't offer extended warranties, but every product has a 12-month warranty.
       needed: 'Protection Plan'
  [w6] Is the warranty still valid if I give the laptop to my sister?
       said:   No, the warranty only applies to the original buyer.
       needed: 'proof of purchase'
```

Read the three blocks in order.

The demo scored 10/10. That number was true, and it described ten questions.

The wider set scored 21/30, or 70%. The same system, on the same day, looks like a different product.

The by-topic table shows where. Orders are 7/7 and shipping is 6/7. Refunds and warranty are each 4/8: half the answers wrong. The demo had one refund question and one warranty question, both the easiest in their topic. Eight of the nine failures are in the two topics where a wrong answer costs the shop money.

The failure list shows why, and it is the most useful block. Every failing answer is fluent, polite and confident. Several are invented: the prompt says nothing about return shipping, so the model wrote "Return shipping is always free", which sounds like something a shop would say. This is the normal way LLM systems fail. They do not crash or return an error. They return a well-written wrong answer, and nothing in your logs marks it as wrong.

Thirty cases did not make Helpline better. They turned "it looked great in the demo" into "it is right 70% of the time, and refunds and warranty are where it fails", which is a statement a team can act on before launch, not after.

## A prompt change that fixes one answer and breaks two

After the opened-headphones complaint, an engineer does the natural thing and adds a line to the instructions:

```python
PROMPT_V2 = PROMPT_V1 + """
IMPORTANT: opened items are refunded minus a 15% restocking fee. Always mention the return rules."""
```

They try the headphones question. The answer is now right. They try two or three of the demo questions; still right. The change ships.

`code/ch01/prompt_change.py` runs both prompt versions over the same 30 cases and records which cases changed status:

```python
for case in cases:
    reply_v1 = answer(case["question"], PROMPT_V1)
    reply_v2 = answer(case["question"], PROMPT_V2)
    ok_v1, ok_v2 = is_correct(case, reply_v1), is_correct(case, reply_v2)
    correct_v1 += ok_v1
    correct_v2 += ok_v2
    if ok_v2 and not ok_v1:
        fixed.append((case, reply_v1, reply_v2))
    if ok_v1 and not ok_v2:
        broken.append((case, reply_v1, reply_v2))
```

Run `python -m ch01.prompt_change`:

```text
Prompt v1: 21/30 correct
Prompt v2: 20/30 correct

Fixed by v2: 1
  [r3] I opened the box. Can I still return my headphones?
       v1: Yes. You can return them within 30 days of delivery for a full refund.
       v2: Yes. Opened items can be returned within 30 days of delivery, minus a 15% restocking fee.

Broken by v2: 2
  [r4] I returned my unopened keyboard. Will I get the full amount back?
       v1: Yes, you will get a full refund within 5 business days.
       v2: You will be refunded within 5 business days, minus a 15% restocking fee.
  [w2] My headphones stopped working after 3 months. What can I do?
       v1: That is covered by the 12-month warranty. Start a warranty claim under Account > Orders.
       v2: Returns are accepted within 30 days of delivery, so the headphones are outside the return window.

The ten demo questions under v2: 10/10 correct
```

The change fixed the case it was written for and broke two that had been working. The model now applies the restocking fee to an unopened keyboard, and it answers a warranty question as if it were a return question, because the new line told it in capital letters to always mention the return rules. The total went from 21 to 20: the fix made the product slightly worse.

A case that used to pass and now fails is a **regression**. The word means the same as in ordinary software, but regressions in LLM systems are harder to see for two reasons. An instruction in a prompt is not scoped to one code path the way an `if` statement is; every word of the prompt influences every output. And the last line of the output shows that the ten demo questions still score 10/10 under version 2, so anyone re-checking the demo set sees nothing wrong.

Without the 30 cases, the engineer has verified one fix and shipped two new failures. With them, the regression is visible about a second after the change is made, with the before and after text side by side.

The scripted replies in this example were written to show the effect clearly. The effect itself is ordinary: emphasised instructions get over-applied, and a change aimed at one behaviour moves others. You will see it in your own product the first time you compare two prompt versions on a fixed set of cases.

## What evals are used for across a product's life

The same basic machinery (cases, a system under test, scores) answers different questions at different stages.

**Choosing a model.** Providers offer several models at different prices and speeds, and new ones arrive every few months. Public leaderboards tell you how models do on someone else's tasks. Running your own cases against three candidate models tells you how they do on yours, and whether the cheaper model is good enough.

**Changing a prompt.** This is the daily use. Before the change, you have a score. After the change, you have another. You look at what was fixed and what regressed, as in the example above, and decide whether to keep the change.

**Catching regressions.** Once you have a set of cases that represents what the product must do, you run it on every change, the way you run unit tests in CI. Model version upgrades, edits to the facts in the prompt and changes to the surrounding code all get the same check. Chapter 12 covers running evals in CI.

**Deciding to ship.** "Is it good enough to launch?" becomes a question with a written answer: for example, at least 95% on refund and warranty cases, and no case where the assistant invents a policy. The threshold is a product decision. The eval makes it possible to state and check it.

**Monitoring production.** After launch, real users send inputs you never imagined. You score a sample of real traffic, watch the rate over time, and feed the failures you find back into your set of cases. Chapter 13 covers this.

These are one activity repeated, not five different systems. A team that builds a decent set of cases and scoring for prompt changes can reuse most of it for model selection, CI and launch decisions.

Evals also change how a team argues. Without them, "the new prompt is better" is settled by whoever is most senior or most confident. With them, the discussion moves to things that can be checked: whether the cases represent real usage, and whether the scoring is right. Those are better arguments to have.

## What is hard about evals

It would be dishonest to present evals as a solved problem. The loop in this chapter is twenty lines. The hard parts are elsewhere.

- **Deciding what "good" means.** The hardest work is often getting a domain expert to say precisely what a correct answer is. For a warranty question it is checkable against the policy. For "was this reply appropriately empathetic?" it takes real effort to define.
- **Scoring free text.** The `must_contain` check above is crude: it passes any answer that contains "30 days", including a wrong one. Better scoring methods exist (code checks, a second model acting as a judge, human review) and each has costs and errors of its own. Chapters 5 to 7 cover them.
- **Having the right cases.** An eval tells you about the cases in it. If your 30 cases miss a whole category, your score is silent about that category. Chapter 4 covers building datasets and chapter 8 covers learning from failures.
- **Small numbers.** With 30 cases, a move from 21 to 20 correct is one case. Whether a difference like that reflects a real change or run-to-run noise is a statistics question, covered in chapter 15.
- **Cost and time.** Every case is at least one model call. A large eval on every commit can be slow and expensive, and teams make deliberate trade-offs about what runs when.

A score is evidence, not proof. A team with an imperfect eval that it runs on every change is in a much stronger position than a team with none, as long as it remembers what the eval does not cover.

## A map of this book

**Chapters 1 to 3: foundations.** This chapter explains why evals exist. Chapter 2 defines the vocabulary: case, dataset, scorer, metric, run, baseline and the rest. Chapter 3 builds a small eval harness in plain Python, which the rest of the book reuses.

**Chapters 4 to 8: the core skills.** Building the dataset (4). Scoring with code (5). Scoring with a model as judge, and checking that the judge is trustworthy (6). Human review and measuring agreement between reviewers (7). Error analysis: reading failures systematically to find out what is wrong (8).

**Chapters 9 to 11: evaluating particular kinds of system.** Systems that search documents and answer from them (9). Agents that take actions with tools (10). Common tasks such as classification, extraction and summarisation (11).

**Chapters 12 to 14: evals in production engineering.** Evals in CI and as release gates (12). Online evaluation and A/B tests on real traffic (13). Evaluating model upgrades and fine-tuned models (14).

**Chapters 15 to 17: judgement.** The statistics you need to tell a real difference from noise (15). Running an eval programme in a team (16). Interview preparation (17).

Every chapter follows the same pattern: the idea, then runnable plain-Python code, then the same task in one industry tool. Five fictional companies recur: Helpline (customer support), Lexa (legal question answering), Journa (clinical note-taking), Kvartal (search over financial filings) and Buildr (an agent that builds web apps).

The plain-Python code comes first on purpose. Tools change their APIs and their pricing; the ideas underneath do not. If you can write the loop yourself, you can pick up any of the tools in an afternoon and you can tell what a tool is doing for you.

## Tool walkthrough: the eval tool landscape

This chapter has no single tool to walk through, because you have not built anything a tool would replace yet. What follows is a map of the kinds of tool that exist, so the names mean something when later chapters use them. The descriptions were checked against each project's own documentation in November 2026. They describe where each tool sits, not everything it does, and several tools span more than one category.

There are four broad categories.

**Experiment and eval platforms.** Hosted or self-hosted applications that store your datasets, run your system over them, store the scores, and show runs side by side in a web interface. They replace the "save results and compare two runs" part of a home-made harness, and add sharing, history and a place for non-engineers to look at outputs.

**Tracing and observability.** Tools that record what your application did on each request: every model call, its prompt, its output, timing and cost. They answer "what happened on this request?" in development and production. Most platforms in the first category also do this, because production records are the best source of new eval cases.

**Open-source scoring libraries.** Python packages that give you ready-made ways to score outputs, so you do not write each one from scratch.

**Test runners.** Command-line tools that run a set of cases and checks and report pass or fail, built to sit in CI next to your unit tests.

Where seven common tools sit:

- **Braintrust** is a hosted platform covering both evaluation and observability. An evaluation has three parts (data, a task and scores), and each run is stored as an experiment that you can compare with others. Its documentation describes it as an observability platform for instrumenting, understanding and improving agents. Chapter 3 uses it. Docs: https://docs.braintrust.dev/
- **Langfuse** describes itself as an open-source AI engineering platform. It covers observability (tracing), prompt management and evaluation, including datasets, experiments and human annotation. Docs: https://langfuse.com/docs
- **LangSmith** is the platform from the company behind the LangChain framework. Its documentation lists observability, evaluation, prompt engineering and deployment, and states that it works with many frameworks and providers. Docs: https://docs.langchain.com/langsmith/home
- **MLflow GenAI** is the LLM-focused part of MLflow, an open-source project under the Linux Foundation that many teams already run for classical machine learning. It offers tracing, evaluation with built-in and custom scorers, and a prompt registry. Docs: https://mlflow.org/docs/latest/genai/
- **promptfoo** describes itself as an open-source CLI and library for evaluating and red-teaming LLM apps. You describe prompts, models and test cases with checks in a YAML configuration file and run them from the command line or in CI. It is the clearest example of the test-runner category. Docs: https://www.promptfoo.dev/docs/intro/
- **DeepEval** is an open-source LLM evaluation package that plugs into pytest, so eval cases are written and run much like tests, with the command `deepeval test run`. It sits between the scoring-library and test-runner categories. A hosted companion product, Confident AI, is optional. Docs: https://deepeval.com/docs/getting-started
- **Ragas** is an open-source (Apache-2.0) Python library of evaluation metrics, with support for writing custom metrics and for generating test data. It is a scoring library: you bring your own outputs and it scores them. Docs: https://docs.ragas.io/en/stable/

Three points help when choosing among these later.

The categories overlap and are converging. Platforms ship scoring libraries, scoring libraries add result storage, and almost everything does some tracing. Choose by what your team lacks most, not by feature lists.

None of these tools decides what a good answer is for your product, writes your cases, or reads your failures. They store, run, display and compare. The Helpline team's problem was not a missing tool. It was that nobody had written down 30 questions.

Everything these tools do can be started in plain Python, which is what this book does first in every chapter. A team with 30 cases in a file and a script in CI has an eval. A team with a platform subscription and no cases does not.

## Common mistakes

- **Treating the demo as evidence.** A demo shows that the system can produce good outputs. It says nothing about how often. The demo inputs were chosen by the people who wrote the prompt.
- **Checking only the thing you just fixed.** After a prompt change, people re-try the failing input and stop. The regression is somewhere else.
- **Trying each input once.** With non-deterministic outputs, one good sample does not show the output is reliably good. For important cases, run them several times.
- **Waiting for a perfect eval.** Teams postpone evals until they have a big dataset and a sophisticated scoring method. Thirty cases and a substring check found nine failures in this chapter. Start small and improve.
- **Trusting the number without reading outputs.** A score of 70% is only as good as the cases and the check behind it. Read the failures, and read a sample of the passes too, because a crude check passes some wrong answers.
- **Writing the cases alone.** The engineer who wrote the prompt writes cases the prompt handles. Get cases from support tickets, from domain experts and from real usage.
- **Assuming the model is fixed.** A provider's model update can change behaviour while your code stays the same. Without an eval to re-run, you find out from customers.
- **Buying a tool first.** A platform does not create cases or define what "correct" means. Do that work first, then pick a tool that fits it.

## Summary

An LLM is a text-in, text-out service that you steer with a prompt. Its outputs are free text, the same input can give different outputs, and its behaviour can change when the provider updates the model. Unit tests assume deterministic code and one exact right answer, so they cannot be the main quality check for model behaviour, though they remain right for the code around the model.

An eval is a repeatable measurement: a fixed set of inputs, the system under test run on each, a score for each output, and a summary. It answers "how often is it right, and where does it fail?". A vibe check is the same activity done by hand on a few inputs, with no record and no repeatability.

Helpline scored 10/10 on its demo and 21/30 on a wider set, with half of all refund and warranty answers wrong. One prompt change fixed one case and broke two, and the demo questions still showed 10/10. A fixed set of cases makes both facts visible in seconds.

Evals are used to choose models, to change prompts safely, to catch regressions, to decide whether to ship and to monitor production. They are imperfect, and the rest of this book is about making them good enough to rely on.

## Terms introduced

- **LLM (large language model)**: a program trained on large amounts of text that takes text as input and produces text as output by repeatedly predicting what comes next.
- **prompt**: the text sent to a model, including the user's input and any instructions and facts added around it.
- **output (completion)**: the text a model returns in response to a prompt.
- **non-determinism**: the property that the same input can produce different outputs on different calls.
- **eval**: a repeatable measurement of how well an AI system does a job, made by running it on a fixed set of inputs and scoring the outputs.
- **vibe check**: judging a system by trying a few inputs by hand and deciding the outputs look good, with no fixed inputs and no record.
- **regression**: a case or behaviour that used to be right and became wrong after a change.
- **system under test**: the exact combination of model, prompt and surrounding code that an eval measures.

## Interview questions

**1. Why can't you rely on unit tests alone to check an LLM feature?**
Unit tests assume deterministic code and a single exact expected value. LLM outputs are free text with many correct wordings, the same input can give different outputs, and the system is right at some rate, not always or never. You still unit-test the code around the model, but model behaviour needs a measurement over many examples: an eval that reports a rate and lists the failures.

**2. What is the difference between an eval and a vibe check?**
Both involve looking at outputs. A vibe check uses a few inputs chosen on the spot, is judged by eye and leaves no record, so it cannot be repeated or compared over time. An eval uses a fixed, written set of inputs, a defined way of scoring, and stored results, so two versions of the system can be compared on the same cases. Vibe checks are still useful for quick exploration; they are not sufficient for release decisions.

**3. You changed a prompt to fix a customer complaint and the fix works. What do you do before shipping?**
Run the full set of eval cases on the old and new prompt and compare case by case, not only the total. I look for regressions: cases that passed before and fail now. Prompt instructions are not scoped to one behaviour, so a fix for one question can change answers to unrelated ones. I also add the complaint itself as a new case so it stays fixed.

**4. Your team's assistant scored 10/10 in a demo. What would you ask before agreeing to launch?**
Who chose the ten questions and how; whether they cover each topic the product must handle, including the costly ones; whether each was tried more than once; and what the score is on questions written by someone other than the prompt's author, ideally drawn from real tickets. Ten hand-picked passes show the system can work, not how often it does.

**5. What does "system under test" mean for an LLM product, and why does it matter?**
It is the full combination being measured: the model and its version, the prompt, any facts or documents supplied, settings, and the code around the call. A score belongs to that exact combination. If any part changes, including a provider-side model update, earlier scores no longer describe the system, so you re-run the eval.

**6. Where in a product's life do evals get used?**
When choosing between models, on your own cases instead of public leaderboards; on every prompt or code change during development; in CI to catch regressions; as a written bar for the launch decision; and in production, by scoring samples of real traffic and feeding failures back into the case set. The same cases and scoring are largely reused across these stages.

**7. How would you start evaluating a feature that has no evals today?**
Collect 20 to 50 realistic inputs, preferably from real usage or from a domain expert, and write down what a correct output must contain for each. Run the current system, score with the simplest check that works, and read every failure. That gives a baseline number and a list of problems within a day. Then improve the cases and the scoring step by step instead of waiting to design a complete framework.

**8. What are the limits of a simple substring check as a way of scoring?**
It passes any output that contains the string, including one that contradicts it elsewhere, and fails correct outputs that use different wording, such as "thirty days" for "30 days". It cannot judge tone, completeness or whether extra false claims were added. It is a reasonable first check for factual answers and a poor final one, which is why later methods add code-based checks, model judges and human review.

## Exercises

Solutions are in `code/ch01/solutions/`.

1. **Break the change down by topic.** Modify the comparison so it prints, for each of the four topics, the number correct under prompt v1 and under v2. Notice that the refunds row shows no change even though two refund cases changed status, and explain why a per-topic total can hide a regression. (Solution: `ex1_by_topic.py`.)
2. **One sample versus many.** Write a fake `answer` function that gives the right return window 90% of the time and a wrong one 10% of the time, using `random.Random` with a fixed seed. Run one case once, then 10, 100 and 1,000 times, and print the share correct each time. (Solution: `ex2_repeats.py`.)
3. **Add a topic.** Write five cases about payments, a topic the 30 cases do not cover, and run them against prompt v1. The scripted Helpline has no canned replies for them, so they will fail; say what that result tells you about the previous 70% score. (Solution: `ex3_new_cases.py`.)
4. **Your own product.** For an LLM feature you know (or one of the five companies in this book), write ten inputs and, for each, one sentence on what a correct output must contain. Mark which of the ten you would have thought of for a demo. There is no single solution; compare your list with a colleague's.
