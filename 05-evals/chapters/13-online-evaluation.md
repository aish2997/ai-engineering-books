# Chapter 13: Online evaluation: A/B tests and production feedback

**What you will learn**

- Why a system can win offline and show no gain in production, and what only production can tell you.
- What to log, and how to read implicit and explicit user feedback without being misled by the bias in each.
- How to score a sample of production traffic with the scorers you already have, and how to alert when the scores drift.
- How an A/B test works from first principles: assignment, the unit of randomisation, a primary metric, guardrail metrics, duration, and why checking early misleads.
- Lower-risk ways to expose a change (shadow traffic, canary releases), and what to do when an A/B test is not possible.
- How to turn production failures into new offline cases, so the two kinds of evaluation improve each other.

Everything so far has been offline evaluation: you run the system on a dataset you built and score the outputs before users see them. **Online evaluation** measures the system on real traffic, after or during release. Offline evals tell you whether a change is safe to try. Online evaluation tells you whether it helped.

This chapter gives the intuition for the statistics and leaves the formulas to chapter 15. All code is in `code/ch13/` and runs offline from the `code/` folder. There is no production system behind this book, so `simulate.py` generates a production log with a fixed seed; the analysis scripts read only the log, as they would in production.

## Why offline and online results differ

An offline score is a statement about your dataset. A production result is a statement about your users. They come apart for three reasons.

**Real inputs differ from your dataset.** A dataset is assembled by people with opinions about what matters. They over-collect hard and interesting cases, because those are where systems fail and where the work is. Real traffic is mostly routine. Real questions are also shorter, vaguer, misspelled, and about things nobody on the team thought of. Even a dataset sampled from production goes stale as users, products and the world change.

**Users react to the whole product.** An offline scorer sees an answer. A user experiences an answer that took four seconds to arrive, inside an interface, while trying to get something done. A more accurate answer that arrives slower can leave users no better off. A correct answer that is twice as long may be read less.

**The offline metric is a stand-in.** "Answer judged correct" is not the same thing as "user got what they needed". Scorers have their own errors (chapter 6), and the property they measure is at best closely related to the outcome the business cares about.

None of this makes offline evals less necessary. They are fast, cheap, safe and repeatable, and they are the only way to check a change before it reaches anyone. They are a filter. Production is the measurement.

## What to log

You cannot evaluate online what you did not record. For every request, log a trace (the full record of one request through the system, chapter 2) with:

- **Identifiers**: a trace id, a user or account id, a session or conversation id, a timestamp.
- **Inputs and outputs**: the user's input, the final output, and the intermediate steps, including retrieved passages and tool calls with their results.
- **Versions**: the prompt version, model version, retrieval configuration, and the experiment variant the user was assigned to. Without these you cannot attribute a change in behaviour to a change in the system.
- **Operational numbers**: latency, input and output tokens, cost, errors, retries.
- **What happened next**: every feedback signal described in the next section, joined to the trace id.

Decide on privacy before the first log line is written. Traces contain what users typed, which often includes PII (personally identifiable information, chapter 4). Redact or tokenise it at write time, restrict who can read raw traces, set a retention period, and check what your terms and the law allow you to keep and to use for evaluation.

One simulated Kvartal trace (Kvartal answers questions over company earnings reports and filings):

```json
{
  "trace_id": "t01-0000", "day": 1, "user_id": "u1073", "variant": "treatment",
  "question": "What was Nordvik Energi's revenue in Q1 2026?",
  "question_type": "single",
  "context": ["Nordvik Energi Q1 2026 report: revenue was 248 million euros."],
  "answer": "Nordvik Energi's revenue in Q1 2026 was 248 million euros [1].",
  "latency_ms": 2978, "cost_usd": 0.00598, "followup": false, "thumbs": null
}
```

## Feedback: implicit and explicit

Users tell you how the system is doing in two ways.

**Explicit feedback** is what users say when asked: a thumbs up or down, a star rating, a written comment. It is easy to interpret and badly biased as a sample. Few users give it. In the simulated log, 316 of 8,400 traces have a thumbs rating, under 4%. Those who rate are not typical: people click when they are annoyed or delighted, and rarely when the answer was merely fine. So the thumbs-down rate among rated traces says little about the rate among all traces. Ratings also blend everything the user feels, including things your system did not cause, and users cannot rate what they cannot judge: a confidently wrong answer about a filing often gets a thumbs up.

**Implicit feedback** is what users do, recorded without asking:

- **Edits**: how much the user changed a draft before using it. Heavy editing suggests a poor draft.
- **Retries and rephrasing**: asking the same thing again, or pressing regenerate.
- **Copy**: copying the answer, or accepting a suggestion.
- **Abandonment**: leaving mid-task without the action that marks success.
- **Escalation to a human**: asking for an agent in a support product.
- **Task completion**: the order was placed, the document was sent, the ticket was closed.
- **Follow-up questions**: for a question-answering product, an immediate follow-up often means the first answer did not do the job.

Implicit signals exist for every user, which removes the who-chooses-to-respond bias. Their weakness is ambiguity. A follow-up question can mean the answer failed, or that it was good enough to make the user curious. A copy can mean "this is right" or "I'm pasting this into a complaint". No follow-up can mean satisfaction or giving up. Each signal is evidence, and none is a verdict.

Three working rules follow. Use explicit feedback to find examples to read, and be wary of it as a rate. Use implicit signals for rates and comparisons, since they cover everyone, and validate each one by reading samples: take fifty traces with a follow-up and fifty without, and check that the signal separates good answers from bad more often than not. And compare like with like: a signal that is ambiguous in absolute terms is still useful for comparing two variants, because the ambiguity affects both equally.

## Online scoring: sampling production traffic

You do not have to wait for users to react. The scorers from earlier chapters can run on production traces. This is **online scoring**: take a sample of logged traces and score them with code-based scorers and LLM judges, continuously.

Two things change from offline scoring. There is no reference answer, so every scorer must be reference-free (chapter 6): it judges the output from the input and context alone. And you cannot afford to judge everything, so you choose a sample. **Sampling production traffic** means scoring a fraction of traces, selected so that the fraction represents the whole. Code-based scorers are nearly free and can run on every trace; LLM judges cost a model call each, so they get a sample.

Select the sample with a hash of the trace id. It is random with respect to content, and it is reproducible: the same trace is always in or out. From `code/ch13/assign.py`:

```python
def bucket(unit_id: str, salt: str, buckets: int = 10_000) -> int:
    """A stable number in [0, buckets) for this id. Same input, same bucket, on any machine."""
    digest = hashlib.sha256(f"{salt}:{unit_id}".encode()).hexdigest()
    return int(digest[:12], 16) % buckets


def sampled(trace_id: str, rate: float, salt: str = "online-scoring") -> bool:
    """The same trick picks a stable sample of traces: about `rate` of them."""
    return bucket(trace_id, salt) < rate * 10_000
```

`code/ch13/online_scoring.py` wraps each sampled trace in an `evalkit` `Case` and runs three scorers. Two are code: `has_citation`, and `numbers_grounded`, which checks that every figure in the answer appears in the question or the retrieved context. One is a judge, `answers_question`. The "task" is a lookup, because the system already ran:

```python
def score_sample(log: list[dict], rate: float = SAMPLE_RATE, name: str = "online") -> RunResult:
    """The 'task' is a lookup: the system already ran, in production."""
    cases = [
        Case(id=t["trace_id"], input=t, tags=[t["variant"], t["question_type"], f"day-{t['day']:02d}"])
        for t in log if sampled(t["trace_id"], rate)
    ]
    return run_eval(name, lambda trace: trace["answer"], cases, [has_citation, numbers_grounded, answers_question], max_workers=8)
```

```
$ python3 -m ch13.online_scoring
logged traces: 8400   sampled at 10%: 832   judge calls: 832

scorer                  all  control  treatment  single  multi
has_citation           0.90     0.88       0.92    0.91   0.70
numbers_grounded       0.96     0.96       0.96    0.96   0.92
answers_question       0.94     0.92       0.95    0.94   0.78

multi-document traces in the sample: 37

example failure t01-0503:
  Q: What was Tindra Software's operating profit in Q2 2026?
  context: ['Tindra Software Q2 2026 report: operating profit was 512 million euros.']
  A: Tindra Software's operating profit in Q2 2026 was 800 million euros [1].
  not in context: ['800']
```

The offline judge here is a scripted stand-in that recognises non-answers; with `EVALBOOK_LIVE=1` the same prompt goes to a real model.

Two cautions when reading the table. The `multi` column rests on 37 traces, because multi-document questions are rare; a uniform sample gives rare slices too few examples. If a rare slice matters, sample it at a higher rate (stratified sampling) and weight the results back when you compute an overall figure. And small gaps between columns of a few hundred traces each, such as 0.88 against 0.92, are within the range that sampling alone produces.

A judge used online needs the same calibration as offline (chapter 6), and re-checking from time to time on fresh traces, because production inputs wander away from the ones it was calibrated on.

## Drift and alerting

**Drift** is a change over time in the system's inputs or behaviour that happens without a release. Users start asking about something new. A provider updates a model behind an alias. A data source changes its format. Offline evals cannot see drift, because the dataset stands still.

With online scores per day, a basic drift check compares each day with a reference period and alerts when a score falls too far. `code/ch13/drift.py` uses days 1 to 7 as the reference and alerts on a drop of more than 0.06. In the simulated log, a company whose filings are not in the index starts reporting on day 10:

```
$ python3 -m ch13.drift
reference (days 1-7): answers_question 0.94  numbers_grounded 0.96

day   scored  answers_question  numbers_grounded  new-company share  alert
1        114              0.98              0.96                 0%
...
8        115              0.93              0.94                 0%
9        120              0.94              0.97                 0%
10       125              0.78              0.93                21%  ALERT: answers_question
11       123              0.76              0.85                27%  ALERT: answers_question, numbers_grounded
12       123              0.82              0.89                26%  ALERT: answers_question, numbers_grounded
13       112              0.78              0.84                25%  ALERT: answers_question, numbers_grounded
14       124              0.73              0.85                26%  ALERT: answers_question, numbers_grounded
```

(Days 2 to 7 are omitted here; they range from 0.90 to 0.94 on `answers_question`.) The last column is an input statistic: the share of questions naming a company not seen in the reference week. Track inputs as well as scores. Input drift (new topics, longer questions, a new language) explains score drift and often shows up first.

Setting the alert threshold is a trade between missed drift and false alarms. Normal days here vary between 0.90 and 0.98 on about 120 scored traces, so a threshold tighter than that range would page someone weekly for nothing. More scored traces per day make the daily figure steadier and allow a tighter threshold. Alert on a sustained drop (two consecutive days, or a rolling average) if single-day noise is a problem, and send the alert to someone who can act, with a link to the failing traces.

## A/B tests

Online scoring tells you how the current system is doing. To learn whether a change is better, you compare, and comparing in production has a trap: if you release a change on Monday and the numbers improve, you cannot tell the change from everything else that differed that week.

An **A/B test** removes the trap by running both versions at the same time on randomly divided users. The group that gets the current system is the **control**. The group that gets the change is the **treatment**. Because assignment is random, the two groups are alike in everything except the system they see, so a difference in outcomes beyond chance was caused by the change.

**Random assignment** must be stable: the same user always gets the same variant. Hashing does both jobs. From `code/ch13/assign.py`:

```python
def assign(user_id: str, experiment: str, treatment_share: float = 0.5) -> str:
    """The experiment name is the salt, so each experiment shuffles users afresh."""
    return "treatment" if bucket(user_id, experiment) < treatment_share * 10_000 else "control"
```

```
$ python3 -m ch13.assign
retrieval-v2: {'treatment': 597, 'control': 603}
same answer when asked again: True
overlap with a second experiment, answer-style-v3:
  control    in the first, control    in the second: 320
  control    in the first, treatment  in the second: 283
  treatment  in the first, control    in the second: 285
  treatment  in the first, treatment  in the second: 312
10% rollout: {'treatment': 117, 'control': 1083}
users in the 10% rollout who stay in treatment at 50%: 117 of 117
```

No table of assignments is stored; any server computes the same answer from the id. Salting with the experiment name makes two experiments independent of each other, as the four roughly equal cells show. And raising the treatment share from 10% to 50% keeps every early user in treatment, so nobody flips between versions during a ramp-up.

**The unit of randomisation** is the thing you assign: a user, an account, a session or a single request. Choose the unit at which experiences are independent. For most products that is the user or, for business software, the account. Assigning per request lets one user see both versions, which muddles their behaviour and feels inconsistent; `solutions/ex1_request_level.py` shows 84% of repeat users would see both pipelines. Analyse at the same unit: 8,400 questions from 1,173 users are not 8,400 independent observations, because a few heavy users contribute many questions.

**A primary metric chosen in advance.** Before the test starts, write down the one metric that decides it, and which direction is good. If you choose afterwards, you will find some metric among twenty that moved in your favour by chance. Kvartal's primary metric is the share of questions answered without a follow-up question.

**Guardrail metrics** are the things that must not get worse while you improve the primary metric: latency, cost, error rate, safety incidents, complaints. A **guardrail metric** has a limit, not a target. A change that wins on the primary metric and breaks a guardrail does not ship as it is.

**How long to run.** Long enough to gather the number of users needed to see an effect of the size you care about (chapter 15 shows how to calculate it), and in any case whole weeks, because weekday and weekend usage differ. Decide the duration before starting.

**Why peeking misleads.** It is tempting to check the dashboard daily and stop when the treatment is ahead. The problem is that a gap between two identical systems wanders up and down by chance, and if you look every day you give chance fourteen opportunities to cross your line. `code/ch13/peeking.py` simulates 2,000 experiments in which both variants are the same system:

```
$ python3 -m ch13.peeking
2000 experiments with no real difference, 14 days each
declared a winner when checked once, at the end:      5.3%
declared a winner on some day when checked every day: 22.4%
```

Checking once at the planned end gives a false winner about 1 time in 20, which is the error rate the usual test is designed to have. Stopping at the first good-looking day gives one more than 1 time in 5. Look at guardrails daily, to stop a harmful test. Read the primary metric at the end. (There are methods built for continuous monitoring, called sequential tests; use one deliberately if you need to stop early.)

## Proxy metrics, noisy outcomes and small effects

The outcome a business cares about is usually slow or rare: customers renew, analysts trust the product, support costs fall. You cannot run a two-week test on annual renewal. So you measure a **proxy metric**: something quick to observe that you believe moves with the real outcome. "Answered without a follow-up" is a proxy for "the user got what they needed".

A proxy is a hypothesis, and it can be gamed, including by accident. If follow-ups count against you, an answer that ends the conversation scores well whether it helped or discouraged the user. Check a proxy in two ways: read traces on both sides of it, and when the slow outcome finally arrives, see whether the proxy predicted it.

**A short Helpline example.** Helpline, the support assistant for an online electronics shop, used escalation-to-human rate as its outcome metric: the share of conversations handed to an agent. Lower looked better, since each escalation costs agent time. A redesign moved the "talk to a person" option behind two more clarifying questions, and the rate fell from 24% to 17% (the book's example figures). Over the same weeks, the share of customers who contacted support again within 72 hours about the same order rose from 9% to 15%, and abandonment mid-conversation rose. The assistant was not resolving more; it was making a human harder to reach. Escalation rate measures deflection, and deflection is only good when the problem was solved. The team kept the metric and paired it with guardrails that move the other way when it is gamed: repeat contact, abandonment, and a sampled judge score for "was the issue resolved". They also sliced it by ticket type, because some tickets, such as a refund dispute, should always reach a person.

**Noisy outcomes and small effects.** LLM product changes often produce small effects on outcome metrics: a point or two. User behaviour is noisy: the same user asks follow-ups for many reasons unrelated to your change. Detecting a 1-point change in a rate near 80% takes tens of thousands of users per variant, which many products do not have. The practical consequences: expect many tests to end with "no detectable difference"; do not read that as "no difference", only as "smaller than this test could see"; prefer metrics that respond more directly to the change (an online judge score on the affected slice is far more sensitive than a business outcome); and segment by the kind of request the change was meant to help, deciding the segments beforehand.

## Lower-risk steps: shadow traffic and canary releases

An A/B test exposes real users to an unproven system. Two steps come before it.

**Shadow traffic** means sending a copy of real requests to the new version while users continue to receive answers from the current one. The new version's outputs are logged and scored, never shown. Shadowing costs double the model spend for the shadowed share and gives no user-behaviour signal, since nobody sees the output. It gives you everything else: real inputs, real latency and cost, crash rates, and online scores on real traffic, at zero user risk. It is the cheapest way to find out that your offline dataset does not look like production. Take care with side effects: a shadowed agent must not send the email or issue the refund a second time.

**A canary release** exposes the new version to a small share of users, 1% to 5%, for a short time, watching guardrails only: errors, latency, cost, complaint rate, safety flags. Its purpose is to catch breakage, not to measure improvement, which a sample that small cannot do. If the canary is healthy, widen to a full A/B split. The `assign` function above does this by raising `treatment_share`.

A common sequence is: offline suite, then shadow, then canary, then A/B test, then full rollout, with the option to stop at each step.

**Interleaving, for search and ranking.** When the change is to a ranking (which documents to show), an A/B test is inefficient because each user sees only one ranking. Interleaving mixes results from both rankers into one list for the same user and records which ranker's results get clicked. Every user compares both directly, so it needs far less traffic to find a preference. It tells you which ranking users prefer, not what that does to the final answer or the business, so teams use it to screen candidates before an A/B test.

**Novelty effects.** Users react to change itself. A new interface or answer style can lift engagement for a week because it is new, or depress it because it is unfamiliar, and then settle. For changes users can see, run the test long enough for the curve to flatten, and compare week one with week two before concluding.

## When an A/B test is not possible

Sometimes you cannot run one. Traffic is too low: a business product with 60 customer accounts cannot detect anything but a huge effect. Or the stakes are too high: you would not give half of Journa's doctors an unproven clinical note-taker to see what happens.

What to do instead, roughly in order of strength:

- **Shadow evaluation with expert review.** Run the new version on real inputs in shadow, and have domain experts compare old and new outputs side by side without knowing which is which (pairwise comparison, chapter 6). This is the standard for high-stakes domains.
- **A larger, production-weighted offline set.** If production cannot give you a verdict, make the offline eval resemble production as closely as you can.
- **A staged rollout with close observation.** Release to a few friendly customers, read every trace, talk to the users.
- **Before-and-after comparison, with caution.** Compare the weeks before and after a release, knowing that anything else that changed in those weeks is mixed in. Use it to detect large effects and harm, not to claim small wins.

Say plainly in the write-up which of these you did. "We could not test this in production; ten analysts preferred the new answers on 71 of 100 shadowed questions" is an honest basis for a decision.

## Case: Kvartal's retrieval pipeline that won offline

Kvartal's team rebuilt its retrieval pipeline (the stage that finds passages for the model to answer from, chapter 9), adding a reranking step meant to help with questions that need several documents, such as comparing two quarters.

**Offline.** The eval set had 200 questions, and the new pipeline scored 6 points higher: 0.75 against 0.69. The team considered that decisive.

**Online.** They ran an A/B test for 14 days, randomised by user, with the primary metric fixed in advance (answered without a follow-up) and guardrails on latency, cost and thumbs-down rate. `python3 -m ch13.ab_metrics` reads the log:

```
                             control  treatment    change
users                            594        579
questions                       4238       4162

PRIMARY answered w/o follow-up 0.805      0.805    +0.0 pt
  with shuffled labels, 95% of gaps are within +/-1.8 pt
  verdict: no detectable difference

GUARDRAILS
latency p50 (ms)                1808       2570      +42%
latency p95 (ms)                3344       4693      +40%
cost per question ($)         0.0040     0.0052      +30%
thumbs-down per 1,000           14.4       15.6       +9%
```

The primary metric did not move. The "shuffled labels" line is the intuition for significance without a formula: the script reassigns users to two groups at random 500 times, keeping each user's questions together, and measures the gap each time. With no real difference, 95% of those gaps fall within 1.8 points, so this test could not have detected any real effect smaller than about that. Meanwhile the guardrails moved a lot: median latency up 42%, cost per question up 30%.

**Investigation.** The script's last section splits the primary metric by question type:

```
PRIMARY BY QUESTION TYPE
single-document    95.4% of traffic   0.818   0.809    -0.9 pt
multi-document      4.6% of traffic   0.568   0.724   +15.6 pt
```

The new pipeline is much better at multi-document questions, as designed. Those are 4.6% of real traffic. The offline set told a different story about the mix. `python3 -m ch13.offline` scores both pipelines on the 200 offline cases and then re-weights the result:

```
                            control  treatment    change
single-document                0.86       0.86    +0.0 pt
multi-document                 0.52       0.64   +12.0 pt
dataset mix (50% multi)       0.690      0.750    +6.0 pt
production mix (5% multi)     0.844      0.850    +0.6 pt
```

Half of the offline set was multi-document questions. The engineers who built it had written the hard cases, because those were the ones the old pipeline failed. The offline eval was right about each kind of question and wrong about how much each kind matters. Re-weighting is one line: multiply each slice's score by its share of production traffic.

```python
def reweighted(run: RunResult, weights: dict[str, float]) -> float:
    """Mean score if each slice counted in proportion to `weights` instead of its size in the dataset."""
    return sum(share * run.mean("correct", tag) for tag, share in weights.items())
```

Weighted by the production mix, the offline gain is 0.6 points. That prediction, made before spending two weeks of traffic, would have matched what the A/B test found.

**Outcome.** The team did not ship the new pipeline to everyone: no measurable gain for most users, at 42% more latency and 30% more cost. They did three things. They kept the hard cases in the dataset, since those still find bugs, and began reporting two offline numbers: per-slice scores, and an overall score weighted by the production mix, refreshed monthly from a sample of logged questions. They planned a follow-up test that routes only multi-document questions to the new pipeline, where the gain is. And they added the disagreement itself to their process: whenever offline and online results diverge, someone finds out why before the next experiment.

## Closing the loop

Production is the best source of new test cases you will ever have. Each low-scoring trace, each thumbs-down, each offline-online disagreement is a case your dataset lacked. `code/ch13/harvest.py` takes the scored sample, keeps traces with a failure signal, removes duplicate questions, caps how many it takes per failure type per day so that one common failure cannot flood the dataset, and writes `evalkit` cases:

```
$ python3 -m ch13.harvest
scored traces: 1691   with a failure signal: 396   new cases kept: 42
  failed-answers_question   20
  failed-has_citation       24
  failed-numbers_grounded   15
  thumbs-down               13
  multi-document            8

example new case prod-t10-0026  tags ['from-production', 'single', 'failed-has_citation', 'failed-answers_question']
  input: What was Kestrel Mining's revenue in Q2 2026?
  observed answer: I could not find that in the filings.
saved to ch13/data/new_cases.jsonl
```

Each new case has `expected=None` and `needs_reference: True` in its metadata. The harvest finds the inputs; a person still has to write the reference answer or the pass criteria, and decide whether the observed behaviour was a real failure or a scorer error. After that review, the cases join the regression suite from chapter 12, and the failure cannot return unnoticed.

The whole cycle: offline evals filter changes; shadow, canary and A/B tests measure them on real traffic; online scoring and drift checks watch the released system; and failures flow back into the offline dataset, which keeps its mix honest by re-weighting from production samples.

## Tool walkthrough: Braintrust

Braintrust is a hosted evaluation and observability platform. In this chapter's terms it replaces the log store and `online_scoring.py`: your application sends traces to it, and it runs scorers on a sample of them. It does not replace assignment, the A/B analysis, or your decision about what to measure. Langfuse offers the same pair of features, tracing plus evaluators that run on production traces with filters and sampling, and can be self-hosted.

The code below was written from the Braintrust documentation, checked in November 2026, and was not executed for this book, because it needs an account and an API key. Pages used: `https://docs.braintrust.dev/guides/logs/write` and `https://docs.braintrust.dev/instrument/custom-tracing` (logging), `https://docs.braintrust.dev/instrument/user-feedback` (feedback), and `https://docs.braintrust.dev/evaluate/score-online` (online scoring). For Langfuse: `https://langfuse.com/docs/evaluation/evaluation-methods/llm-as-a-judge`.

**Logging production traces.** With `BRAINTRUST_API_KEY` set in the environment, `init_logger` returns a logger for a project, and `start_span` records one unit of work. The fields are the ones this chapter said to log: input, output, and metadata to filter and group by.

```python
from braintrust import init_logger

logger = init_logger(project="kvartal")


def handle_question(user_id: str, question: str) -> dict:
    variant = assign(user_id, "retrieval-v2")
    with logger.start_span(
        name="answer_question",
        metadata={"user_id": user_id, "variant": variant, "prompt_version": "2026-11-02"},
        tags=[variant],
    ) as span:
        context = retrieve(question, variant)
        answer = generate(question, context)
        span.log(input={"question": question, "context": context}, output=answer)
        return {"answer": answer, "trace_id": span.id}
```

The documentation also shows a `@traced` decorator that logs a function's arguments and return value as a span, which is the quickest way to get nested steps such as retrieval and generation into the trace. It advises putting values you will filter on in `metadata` and not inside `input` or `output`.

**Attaching feedback.** The handler returns `span.id` to the client. When the user reacts, a second endpoint attaches the signal to that span:

```python
def handle_feedback(trace_id: str, thumbs_up: bool, comment: str | None = None) -> None:
    logger.log_feedback(
        id=trace_id,
        scores={"thumbs": 1 if thumbs_up else 0},
        comment=comment,
    )
```

Implicit signals go the same way: a follow-up within five minutes becomes `scores={"no_followup": 0}` on the earlier trace.

**Configuring online scoring.** This part is done in the product's interface. According to the documentation, under the project's **Settings > Online scoring** you create a rule with a name, the scorer functions to run, a **Scope** (a whole trace or individual spans), a filter to select which logs it applies to, and a **Sampling rate**, the percentage of matching traces to score. The form shows an estimate of scorer runs per week before you save, and a **Test automation** option previews results. Scores then appear on the logged traces. The documentation suggests roughly 1 to 10% for high-volume applications and 50 to 100% for low-volume or critical ones, and notes that LLM judge scorers cost more than code scorers, which is the same trade-off as `SAMPLE_RATE` in `online_scoring.py`. Rules can also be created through the REST API.

Mapped to the plain-Python version: the logger replaces the JSON log, a rule's sampling rate and filter replace `sampled(...)` and the list comprehension in `score_sample`, and the scorers attached to the rule replace the `evalkit` scorers. What the tool adds is storage, a trace viewer, and scoring that runs without a job of your own. The drift thresholds, the experiment analysis and the harvest of failing traces into a dataset remain yours to define.

## Common mistakes

- **Shipping on an offline win alone**, or treating an offline score as a forecast of user outcomes without checking the dataset's mix against production.
- **Choosing the primary metric after seeing the results.** With many metrics, one will look good by chance.
- **Stopping the test the first day it looks good.** Peeking turns a 5% false-positive rate into more than 20%.
- **Randomising by request when users make many requests**, then analysing requests as if independent.
- **No guardrails.** A win on the primary metric that adds 40% latency is not a win.
- **Reading thumbs ratings as a rate.** The users who rate are a small, unrepresentative group.
- **Trusting a proxy without reading traces.** Escalation rate fell at Helpline because the human became harder to reach.
- **Reading "no detectable difference" as "no difference".** State what size of effect the test could have seen.
- **Logging without versions.** If a trace does not record the prompt, model and variant, you cannot attribute anything.
- **Letting production failures stay in production.** Each one should become an offline case.

## Summary

Offline evals measure a system on your dataset; online evaluation measures it on your users. They differ because real inputs differ from the dataset, users react to the whole product, and offline metrics are stand-ins. Log full traces with versions and feedback signals. Use implicit feedback for rates and explicit feedback for examples, knowing the bias of each. Score a hashed sample of production traces with reference-free scorers, and alert on drift against a reference period. To judge a change, run an A/B test: stable random assignment by user, one primary metric chosen in advance, guardrails, a fixed duration, and no early stopping. Approach it through shadow traffic and a canary. When offline and online disagree, find out why, usually in the dataset's mix, and feed production failures back into the offline suite.

## Terms introduced

- **online evaluation**: measuring a system's quality on real production traffic, during or after release.
- **online scoring**: running code-based scorers and LLM judges on logged production traces, usually on a sample.
- **sampling production traffic**: selecting a fraction of production traces for scoring or review, chosen so that the fraction represents the whole.
- **explicit feedback**: what users tell you when asked, such as thumbs, ratings and comments.
- **implicit feedback**: what users do that indicates quality, such as edits, retries, copying, abandonment, escalation and task completion.
- **drift**: a change over time in a system's inputs or behaviour that happens without a release.
- **A/B test**: an experiment that runs two versions at the same time on randomly divided users and compares their outcomes.
- **control and treatment**: the group that gets the current system and the group that gets the change.
- **unit of randomisation**: the thing assigned to a variant (user, account, session or request).
- **primary metric**: the single metric, chosen before the test, that decides its result.
- **guardrail metric**: a metric that must not get worse beyond a limit while the primary metric is improved, such as latency, cost or complaints.
- **proxy metric**: a quickly observable metric used in place of a slower or rarer outcome it is believed to track.
- **shadow traffic**: copies of real requests sent to a new version whose outputs are logged and scored but never shown to users.
- **canary release**: exposing a new version to a small share of users for a short time to catch breakage before a wider rollout.
- **interleaving**: mixing results from two rankers into one list for the same user and comparing which ranker's results are chosen.
- **novelty effect**: a temporary change in user behaviour caused by something being new, which fades with time.

## Interview questions

**1. Your new retrieval pipeline scores 6 points higher offline but an A/B test shows no change. What do you check?**
First whether the test could have seen the expected effect: its noise level and duration. Then whether the offline dataset's mix matches production, by splitting both results by question type and re-weighting the offline score by production shares. Often the gain is real but concentrated in a slice that is over-represented offline. I would also check guardrails such as latency, which can cancel a quality gain, and whether the offline scorer measures what the online metric reflects.

**2. Walk me through designing an A/B test for a prompt change.**
State the hypothesis and pick one primary metric and its direction before starting, plus guardrails with limits: latency, cost, error rate, complaints. Choose the unit of randomisation, usually the user, and assign with a salted hash so it is stable and independent of other experiments. Estimate how many users are needed for the smallest effect worth detecting, and fix the duration in whole weeks. Run a canary first. During the test watch only guardrails; read the primary metric at the end, analysed at the user level, with pre-declared segments.

**3. Why is it a problem to check an experiment every day and stop when it reaches significance?**
The measured gap between two variants fluctuates by chance. A significance test is calibrated for one look; each additional look is another chance for noise to cross the line. Simulating identical variants, checking once at the end gives about 5% false winners, and stopping at the first significant day over two weeks gives more than 20%. Either fix the duration and look once, or use a sequential method designed for repeated looks.

**4. Compare implicit and explicit feedback.**
Explicit feedback, such as thumbs and ratings, is easy to interpret but comes from a small, self-selected group, skewed towards strong reactions, and users cannot rate correctness they cannot verify. Implicit feedback, such as retries, edits, copies and follow-ups, covers every user but is ambiguous about meaning. I use explicit feedback to find examples to read, implicit signals for rates and comparisons between variants, and I validate any implicit signal by reading samples from both sides of it.

**5. What is a guardrail metric? Give examples for an LLM product.**
A metric that is not the goal of the experiment but must not degrade beyond a set limit: p95 latency, cost per request, error and timeout rate, safety-policy violations, refusal rate, complaint or thumbs-down rate. A change that improves the primary metric and breaks a guardrail does not ship unchanged.

**6. How would you monitor quality in production for a system with no reference answers?**
Log full traces, then run reference-free scorers on them: code checks on every trace (format, citations present, numbers grounded in the context) and calibrated LLM judges on a hashed sample. Aggregate by day and by slice, compare with a reference period, and alert on sustained drops. Track input statistics as well, since input drift explains score drift. Review a sample of failing traces weekly and turn them into offline cases.

**7. You have 50 enterprise customers and cannot run a meaningful A/B test. How do you evaluate a change?**
Run the new version on shadow traffic and have domain experts compare old and new outputs blind, pairwise. Build the offline set from production samples and weight it to the production mix. Then do a staged rollout to a few customers, reading every trace and talking to the users. I would report it as what it is, without claiming a measured production effect.

**8. A support bot's escalation rate dropped after a release. Is that good?**
Not necessarily. Escalation falls when the bot resolves more, and also when it makes a human harder to reach or when users give up. I would look at repeat contacts within a few days, abandonment, and a sampled resolution score, and slice by ticket type. If escalation fell while repeat contact rose, the bot is deflecting, not resolving.

## Exercises

Solutions are in `code/ch13/solutions/`.

1. **Request-level assignment.** Re-assign the simulated log by trace id in place of user id. How many users who asked more than one question would have seen both pipelines? Explain two ways this damages the experiment. (Solution: `ex1_request_level.py`.)
2. **Sample ratio mismatch.** Write a check that the split between control and treatment matches the planned 50/50. Then drop every trace slower than 4 seconds, as a timeout in the logging path would, and run the check again. Why must this check run before any metric is read? (Solution: `ex2_sample_ratio.py`.)
3. **Sampling rate and drift.** Run the drift scenario at sampling rates of 1%, 5%, 20% and 100%, and print the range of daily `answers_question` scores before and after day 10. What does a lower rate cost you? (Solution: `ex3_sample_rate.py`.)
4. **Route by question type.** Using `ab_metrics.py` and `offline.py` as a starting point, estimate from the log what the primary metric, median latency and cost would be if only multi-document questions went to the new pipeline. State the assumption your estimate depends on. (No solution file; a worked estimate is a few lines combining the per-type rows.)
