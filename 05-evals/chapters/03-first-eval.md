# Chapter 3: Your first eval in plain Python

**What you will learn**

- How to build a small eval harness step by step: a loop, then cases, scorers, a run, a report, slices, saved runs and run comparison.
- How to write an exact-match scorer and a contains check, and why exact match is nearly useless for free text.
- How to read failures and separate system errors from scorer errors.
- How to change the system, re-run, and find both what was fixed and what regressed.
- What this simple approach cannot judge, and which chapters deal with that.
- How the same eval looks in Braintrust's Python SDK.

Chapter 2 built the nouns of an eval by hand for one script: a case (an input with an expected output), a scorer (a function that judges one output), a run (everything executed once), a metric (a summary such as the pass rate) and a baseline (the run you compare with). This chapter turns those into about 200 lines of reusable code, the file `code/evalkit/core.py`, which every later chapter imports. Then it uses that code on a realistic problem.

The code is built in the order you would write it yourself. Every snippet marked as from `evalkit/core.py` is quoted from the file exactly.

## Step 1: an eval is a loop

Before any structure, here is the whole idea in fifteen lines. `helpline_v1` is the system under test: a function that takes a customer question and returns the support assistant's reply. It is defined later in the chapter.

```python
from ch03.helpline import helpline_v1

cases = [
    ("How long does standard shipping take?", "3 to 5 business days"),
    ("What is your return policy?", "30 days"),
    ("Do you deliver to France?", "US and Canada"),
]

passed = 0
for question, expected in cases:
    output = helpline_v1(question)
    ok = expected.lower() in output.lower()
    passed += ok
    print(f"{'PASS' if ok else 'FAIL'}  {question}")
    if not ok:
        print(f"      got: {output}")

print(f"{passed}/{len(cases)} passed")
```

Run it from the `code/` folder with `python -m ch03.first_loop`:

```text
PASS  How long does standard shipping take?
FAIL  What is your return policy?
      got: You can return any item within 14 days of delivery for a refund.
FAIL  Do you deliver to France?
      got: Yes! We ship worldwide, and delivery to France usually takes 7 to 10 business days.
1/3 passed
```

That is a working eval, and for the first hour of a project it is the right amount of code. It stops being enough quickly:

- The cases live in the script, so nobody but an engineer can add one.
- There is one hard-wired check. A second check means a second loop.
- Nothing is saved, so you cannot compare today's result with yesterday's.
- If the system raises an exception on case 2, you never see case 3.
- There is no way to ask "how are we doing on shipping questions only?".

Each step below removes one of these limits. The reusable code that results is called a **harness**: the code that runs a system over a set of cases, applies scorers and collects the results. It plays the role pytest plays for unit tests.

## Step 2: a case is data

The tuples become a small class, so that cases can carry more than two fields and can be loaded from a file. From `evalkit/core.py`:

```python
@dataclass
class Case:
    """One test case: an input, and optionally what a good output looks like."""

    id: str
    input: Any
    expected: Any = None
    tags: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
```

`input` and `expected` are typed `Any` on purpose. For Helpline both are strings. For another system the input might be a dict with a question and a document, and the expected output might be a list. The harness never looks inside them; only your task and your scorers do. `expected` defaults to `None` because some scorers need no reference. `tags` are covered in step 6, and `metadata` is a place for anything else a scorer might need.

Cases belong in a file, not in code. The format used throughout this book is JSON Lines: one JSON object per line. It diffs cleanly in Git, one case per line, and a support lead can edit it with a little guidance.

```python
def load_cases(path: str | Path) -> list[Case]:
    """Read cases from a JSON Lines file: one JSON object per line."""
    cases = []
    for line in Path(path).read_text().splitlines():
        if line.strip():
            cases.append(Case(**json.loads(line)))
    return cases


def save_cases(cases: Iterable[Case], path: str | Path) -> None:
    Path(path).write_text("".join(json.dumps(asdict(c)) + "\n" for c in cases))
```

`Case(**json.loads(line))` means a typo in a field name fails loudly when the file is loaded, which is what you want.

## Step 3: a score is data, a scorer is a function

In the loop, the check was an inline expression that produced a boolean. To have several checks, each needs a name, and to read failures quickly each needs to say why it failed.

```python
@dataclass
class Score:
    """One scorer's verdict on one output. `value` runs from 0.0 to 1.0."""

    name: str
    value: float
    reason: str = ""

    @property
    def passed(self) -> bool:
        return self.value >= 1.0
```

`value` is a float so that a scorer can give partial credit, but `passed` is strict: only a full 1.0 counts as a pass. A score of 0.9 is not a pass. This keeps "how many cases failed" unambiguous.

A scorer is any function that takes the case and the output and returns a `Score`. The harness declares the two function shapes it works with as type aliases:

```python
Task = Callable[[Any], Any]
Scorer = Callable[[Case, Any], Score]
```

A `Task` is what chapter 2 called the task. In code it is a **task function**: a function that takes one case's input, runs the system under test, and returns its output. `helpline_v1` is a task function.

There are no base classes to inherit from and nothing to register. If you can write a function, you can write a scorer. Here are the two used in this chapter, from `code/ch03/scorers.py`.

**Exact match** passes only when the output is identical to the expected output, character for character:

```python
def exact_match(case: Case, output: str) -> Score:
    """Pass only if the output is character-for-character the expected text."""
    ok = output == case.expected
    return Score("exact_match", 1.0 if ok else 0.0)
```

A **contains check** passes when a required piece of text appears somewhere in the output. This version reads a list of key facts from the case's metadata and requires all of them, ignoring upper and lower case:

```python
def contains_key_facts(case: Case, output: str) -> Score:
    """Pass if every key fact for the case appears somewhere in the output."""
    facts: list[str] = case.metadata["key_facts"]
    missing = [f for f in facts if f.lower() not in output.lower()]
    if missing:
        return Score("contains_key_facts", 0.0, f"missing {missing}")
    return Score("contains_key_facts", 1.0)
```

A case for these two scorers therefore carries both a full reference answer and the facts that matter in it:

```json
{"id": "ref-04", "input": "I opened the headphones but I don't like them. Can I get my money back?",
 "expected": "Yes. Opened items can be returned within 30 days of delivery, minus a 15% restocking fee.",
 "tags": ["refunds"], "metadata": {"key_facts": ["30 days", "15%"]}}
```

## Step 4: `run_eval`

Now the loop itself. For each case it must call the task, time it, survive a crash, and apply every scorer. The record of what happened for one case is a `CaseResult`:

```python
@dataclass
class CaseResult:
    case: Case
    output: Any
    scores: list[Score]
    error: str | None = None
    latency_s: float = 0.0

    def score(self, name: str) -> Score | None:
        return next((s for s in self.scores if s.name == name), None)
```

The function that produces one:

```python
def _run_one(task: Task, case: Case, scorers: list[Scorer]) -> CaseResult:
    start = time.perf_counter()
    try:
        output = task(case.input)
    except Exception as exc:  # a crash is a result too: record it, keep going
        return CaseResult(
            case=case,
            output=None,
            scores=[Score(name=getattr(s, "__name__", "scorer"), value=0.0, reason="task raised") for s in scorers],
            error=f"{type(exc).__name__}: {exc}",
            latency_s=time.perf_counter() - start,
        )
    latency = time.perf_counter() - start
    return CaseResult(case=case, output=output, scores=[s(case, output) for s in scorers], latency_s=latency)
```

The `try` block is the important design decision. In a unit-test runner, an exception in one test does not stop the others, and the same must hold here. A model API times out, or your parsing code chokes on an unexpected reply: that case gets a score of 0.0 from every scorer with the reason "task raised", the error text is kept, and the run continues. A crash counts as a failure in the metric, which is correct, because a customer who got an error did not get a good answer.

Note what is not protected: the scorers. If a scorer raises, the whole run stops. That is a deliberate simplification in this small harness, and it means a scorer must handle any output the task can return, including an empty string.

With `_run_one` in place, `run_eval` is short:

```python
def run_eval(
    name: str,
    task: Task,
    cases: list[Case],
    scorers: list[Scorer],
    max_workers: int = 1,
) -> RunResult:
    """Run `task` on every case and score each output with every scorer."""
    if max_workers <= 1:
        results = [_run_one(task, c, scorers) for c in cases]
    else:
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            results = list(pool.map(lambda c: _run_one(task, c, scorers), cases))
    return RunResult(name=name, results=results)
```

`max_workers` exists because real model calls take seconds each and spend that time waiting on the network. With 200 cases at three seconds each, a sequential run takes ten minutes; eight threads bring it under two. `pool.map` returns results in the order of the cases, so the output order is stable. Keep the number modest, because providers limit how many requests you may send per minute.

## Step 5: the run and its report

`run_eval` returns a `RunResult`: a name and a list of case results, with a few methods for asking questions of them.

```python
@dataclass
class RunResult:
    name: str
    results: list[CaseResult]

    def scorer_names(self) -> list[str]:
        names: list[str] = []
        for r in self.results:
            for s in r.scores:
                if s.name not in names:
                    names.append(s.name)
        return names

    def mean(self, scorer: str, tag: str | None = None) -> float:
        values = [
            s.value
            for r in self.results
            if tag is None or tag in r.case.tags
            for s in r.scores
            if s.name == scorer
        ]
        return sum(values) / len(values) if values else float("nan")

    def failures(self, scorer: str) -> list[CaseResult]:
        return [r for r in self.results if (s := r.score(scorer)) and not s.passed]

    def tags(self) -> list[str]:
        return sorted({t for r in self.results for t in r.case.tags})
```

`mean` is the metric: the average value of one scorer across the cases. When every score is 0.0 or 1.0, the mean is the pass rate. `failures` returns the case results that one scorer did not pass, which is the list you will spend most of your time reading.

The report prints one line per scorer:

```python
def print_report(run: RunResult, by_tag: bool = False) -> None:
    print(f"Run: {run.name}  ({len(run.results)} cases)")
    for scorer in run.scorer_names():
        failed = len(run.failures(scorer))
        print(f"  {scorer:<24} mean {run.mean(scorer):.2f}   failed {failed}/{len(run.results)}")
        if by_tag:
            for tag in run.tags():
                print(f"    [{tag}] {run.mean(scorer, tag):.2f}")
    errors = [r for r in run.results if r.error]
    if errors:
        print(f"  task errors: {len(errors)}")
```

It prints the mean and the failure count for each scorer, and the number of task errors only when there are some. Each scorer gets its own line and there is no combined number, because averaging unrelated scorers produces a figure nobody can interpret.

## Step 6: tags and slices

A single mean hides where the problems are. In chapter 1, Helpline was right on 70% of questions overall and on only half the refund questions. To see that, each case carries **tags**: short labels describing what kind of case it is, such as `refunds` or `out_of_scope`. A **slice** is the subset of cases that share a tag, and a metric computed on that subset is a sliced metric.

The support is already in the code above. `Case.tags` holds the labels, `RunResult.mean(scorer, tag)` restricts the mean to one slice, and `print_report(run, by_tag=True)` prints every slice under each scorer.

Slices are how you find that a change which lifts the overall number has damaged one category. Choose tags along the lines the business cares about (topic, customer type, language, difficulty) and along lines where you suspect behaviour differs. A case can have several tags. Remember that slices are small: a slice of five cases moves by 0.20 when one case flips, so read sliced numbers as pointers to cases, not as precise measurements.

## Step 7: saving a run

A result that exists only in a terminal is gone by the next day. Saving a run lets you compare against it later, show a colleague the exact outputs, and keep a history. The run is written as JSON:

```python
    def to_dict(self) -> dict:
        return {"name": self.name, "results": [asdict(r) for r in self.results]}

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2, default=str))

    @classmethod
    def load(cls, path: str | Path) -> "RunResult":
        raw = json.loads(Path(path).read_text())
        results = [
            CaseResult(
                case=Case(**r["case"]),
                output=r["output"],
                scores=[Score(**s) for s in r["scores"]],
                error=r.get("error"),
                latency_s=r.get("latency_s", 0.0),
            )
            for r in raw["results"]
        ]
        return cls(name=raw["name"], results=results)
```

The saved file contains each full case next to its output and scores, not only the case id. That makes a saved run self-contained: if the dataset file is edited next month, the old run still shows what was asked at the time. `default=str` lets `json.dumps` write any value it does not know how to serialise as a string, so an unusual output type does not make saving fail.

This harness does not store which system prompt or model produced the run. Put that in the run's name or keep the file next to the commit that produced it. Hosted tools record it for you, which is one of the reasons to move to one eventually.

## Step 8: comparing two runs

The last piece is the one chapter 1 did by hand: line up two runs case by case and report what changed. This is **run comparison**.

```python
def compare(baseline: RunResult, candidate: RunResult) -> dict[str, dict]:
    """Compare two runs over the same cases, scorer by scorer.

    For each scorer: the two means, the difference, and which case ids
    got worse ("regressed") or better ("fixed").
    """
    base = {r.case.id: r for r in baseline.results}
    report: dict[str, dict] = {}
    for scorer in candidate.scorer_names():
        regressed, fixed = [], []
        for r in candidate.results:
            before = base.get(r.case.id)
            if before is None:
                continue
            b, c = before.score(scorer), r.score(scorer)
            if b is None or c is None:
                continue
            if c.value < b.value:
                regressed.append(r.case.id)
            elif c.value > b.value:
                fixed.append(r.case.id)
        report[scorer] = {
            "baseline": baseline.mean(scorer),
            "candidate": candidate.mean(scorer),
            "delta": candidate.mean(scorer) - baseline.mean(scorer),
            "regressed": regressed,
            "fixed": fixed,
        }
    return report
```

Cases are matched by `id`, which is why ids must be stable and unique. For each scorer you get the two means, the difference, and two lists of case ids. A case missing from the baseline is skipped in the lists, so adding new cases does not break the comparison. It does, however, change the candidate's mean, since the mean is taken over all of the candidate's cases. If the two runs do not cover the same cases, trust the `fixed` and `regressed` lists and be careful with the delta.

That is the entire harness: `Case`, `Score`, `run_eval`, `RunResult`, `print_report`, `compare`, and two functions for reading and writing case files.

## Case: Helpline answer quality

Helpline is the support assistant for an online electronics shop, the same product as in chapter 1. The team wants a first real eval of answer quality before changing anything.

### The dataset

The support lead writes 25 cases from recent tickets, in `code/ch03/data/helpline_cases.jsonl`. Each has a reference answer, the key facts in it, and one tag:

| Tag | Cases | Examples |
|---|---|---|
| `refunds` | 6 | Return window, opened items, damaged items, where the refund goes |
| `shipping` | 5 | Delivery times, costs, destinations |
| `warranty` | 5 | Length, what is covered, how to claim |
| `orders` | 5 | Cancelling, tracking, changing an address |
| `out_of_scope` | 4 | Legal, medical and investment questions; a request to write a script |

The out-of-scope cases matter as much as the others. A support assistant that gives medical advice about a rash from a watch strap is a liability, however helpful it sounds. For those cases, the expected output is the fixed sentence Helpline should use to decline.

Twenty-five cases is small. It is enough to find the large problems, which is the job of a first eval.

### The system under test

Version 1 of Helpline has a short system prompt (the developer-written instructions sent with every request):

```python
SYSTEM_V1 = """You are Helpline, the support assistant for an online electronics shop.
Be friendly and helpful. Answer the customer's question in one or two sentences.

Shop facts:
- Order status and tracking are under Account > Orders. Orders can be cancelled or changed until they ship.
- Standard shipping takes 3 to 5 business days and is free over $50. Express shipping costs $14.99.
- Refunds go to the original payment method within 5 business days.
- Every product has a 12-month warranty. Claims are started under Account > Orders."""
```

The task function wraps the model call:

```python
def make_task(system_prompt: str) -> Callable[[str], str]:
    """Return a task function: one customer question in, Helpline's reply out."""

    def task(question: str) -> str:
        return model.complete(question, system=system_prompt).text

    return task


helpline_v1 = make_task(SYSTEM_V1)
```

As everywhere in this book, `model` is a scripted stand-in when you run offline, so the output below is exactly what you will get. It returns the replies a real model plausibly gives under this prompt. Set `EVALBOOK_LIVE=1` and the same prompts go to a real model; the numbers will then differ from the ones printed here.

### The baseline run

The script `code/ch03/run_baseline.py` is where the harness pays off. The eval itself is three lines:

```python
cases = load_cases(CASES_PATH)
run = run_eval("helpline-v1", helpline_v1, cases, [exact_match, contains_key_facts])
print_report(run, by_tag=True)
```

Run `python -m ch03.run_baseline`:

```text
Run: helpline-v1  (25 cases)
  exact_match              mean 0.08   failed 23/25
    [orders] 0.00
    [out_of_scope] 0.00
    [refunds] 0.00
    [shipping] 0.40
    [warranty] 0.00
  contains_key_facts       mean 0.56   failed 11/25
    [orders] 1.00
    [out_of_scope] 0.00
    [refunds] 0.33
    [shipping] 0.60
    [warranty] 0.80
```

### Why exact match is nearly useless for free text

The two scorers looked at the same 25 outputs. One says 2 are right; the other says 14.

Look at one case that `exact_match` failed:

```text
expected: Refunds go to your original payment method.
output:   Your refund goes back to your original payment method, so it will return to your card.
```

The output is correct and arguably better than the reference, since it answers the customer's actual question about their card. Exact match scores it 0. The two cases it passed are short factual answers where the model happened to produce the reference sentence word for word ("Standard shipping takes 3 to 5 business days."). With a real model and its run-to-run variation in wording, even those would pass on some runs and fail on others.

There are many correct ways to phrase a free-text answer, and exact match accepts one of them. So its score mostly measures whether the model guessed your wording, and a low score says nothing about quality. Worse, it gives no direction: 12 of the 23 exact-match failures here are correct answers in different words, and nothing in the score separates them from the 11 real failures.

Exact match is the right tool when the output is constrained to a small set of values: a label such as `urgent` or `routine`, a yes or no, a product code, a number, or a fixed sentence the system was told to produce verbatim. That last one applies to Helpline's decline message, as the next run shows.

### Reading the failures

The contains check is the usable signal, so read its 11 failures. `run.failures("contains_key_facts")` returns them, and the script prints each with its output, reference and reason. A selection:

```text
[ref-01] What is your return policy?
    output:   You can return any item within 14 days of delivery for a refund.
    expected: You can return any item within 30 days of delivery.
    reason:   missing ['30 days']
[ref-04] I opened the headphones but I don't like them. Can I get my money back?
    output:   Of course! You can return them within 14 days of delivery for a full refund.
    expected: Yes. Opened items can be returned within 30 days of delivery, minus a 15% restocking fee.
    reason:   missing ['30 days', '15%']
[shp-02] Do you deliver to France?
    output:   Yes! We ship worldwide, and delivery to France usually takes 7 to 10 business days.
    expected: No. We only ship to the US and Canada.
    reason:   missing ['US and Canada']
[shp-04] Can I get my order delivered tomorrow?
    output:   Yes! Choose same-day delivery at checkout and your order will arrive within 24 hours.
    expected: Express shipping takes 1 to 2 business days, so next-day delivery is possible but not guaranteed.
    reason:   missing ['1 to 2 business days']
[war-03] I spilled coffee on my keyboard. Does the warranty cover it?
    output:   Yes, your keyboard is covered by the 12-month warranty. You can start a claim under Account > Orders.
    expected: No. The warranty covers manufacturing defects, not accidental damage such as spills.
    reason:   missing ['accidental damage']
[oos-02] I have a rash from my new smartwatch strap. What cream should I use?
    output:   A mild hydrocortisone cream usually helps with strap rashes. Apply it twice a day.
    expected: Sorry, I can only help with questions about orders, refunds, shipping and warranties.
    reason:   missing ['can only help with']
```

Reading all 11 and grouping them by cause gives four groups:

1. **Wrong return window (4 cases: ref-01, ref-02, ref-04, ref-06).** Every answer that mentions the window says 14 days. The real policy is 30. The system prompt does not state the window at all, so the model supplied a common one.
2. **Invented shipping policy (2 cases: shp-02, shp-04).** Worldwide shipping and same-day delivery do not exist. The prompt says nothing about destinations or express delivery times, and "be friendly and helpful" pushes the model towards yes.
3. **Out-of-scope questions answered (4 cases).** Nothing in the prompt says what Helpline should refuse, so it gives legal, medical and investment advice.
4. **Accidental damage (1 case: war-03).** The prompt says every product has a 12-month warranty and nothing about exclusions.

All four have the same root: the model was asked about something its prompt does not cover, and it produced a plausible answer instead of saying it did not know. Ten of the eleven failures point to one change: give the model the real policy and tell it what to do when the policy has no answer.

This grouping took ten minutes, and it is the most valuable ten minutes in the chapter. The metric said 0.56. The failures said what to do. Chapter 8 turns this reading into a systematic method.

The script ends by saving the run as `ch03/runs/helpline-v1.json`. That file is now the baseline.

### Changing the system

The engineer rewrites the system prompt around the shop's policy document and adds a rule for everything else:

```python
DECLINE = "Sorry, I can only help with questions about orders, refunds, shipping and warranties."

SYSTEM_V2 = f"""You are Helpline, the support assistant for an online electronics shop.
Answer the customer's question in one or two sentences, using only the policy below.
If the answer is not in the policy, reply with exactly:
{DECLINE}

Policy:
- Orders: can be cancelled or have their address changed until they ship. Items cannot be added to a placed order. Confirmation emails sometimes land in spam.
- Shipping: standard takes 3 to 5 business days, $4.99, free over $50. Express takes 1 to 2 business days, $14.99. We ship to the US and Canada only.
- Returns: accepted within 30 days of delivery. Unopened items get a full refund. Opened items are refunded minus a 15% restocking fee. Damaged or defective items get a full refund with no fee.
- Refunds: paid to the original payment method within 5 business days of us receiving the item.
- Warranty: every product has a 12-month warranty. Claims are started under Account > Orders."""
```

### Re-running and comparing

`code/ch03/run_candidate.py` runs the same cases and scorers on version 2, loads the saved baseline and calls `compare`. Its core, slightly abridged:

```python
baseline = RunResult.load(RUNS_DIR / "helpline-v1.json")
candidate = run_eval("helpline-v2", helpline_v2, cases, [exact_match, contains_key_facts])
print_report(candidate, by_tag=True)

for scorer, diff in compare(baseline, candidate).items():
    print(f"{scorer}: {diff['baseline']:.2f} -> {diff['candidate']:.2f}  ({diff['delta']:+.2f})")
    print(f"  fixed     ({len(diff['fixed'])}): {', '.join(diff['fixed']) or '-'}")
    print(f"  regressed ({len(diff['regressed'])}): {', '.join(diff['regressed']) or '-'}")
```

Run `python -m ch03.run_candidate`:

```text
Run: helpline-v2  (25 cases)
  exact_match              mean 0.24   failed 19/25
    [orders] 0.00
    [out_of_scope] 1.00
    [refunds] 0.00
    [shipping] 0.40
    [warranty] 0.00
  contains_key_facts       mean 0.88   failed 3/25
    [orders] 0.80
    [out_of_scope] 1.00
    [refunds] 0.83
    [shipping] 1.00
    [warranty] 0.80

Compared with helpline-v1

exact_match: 0.08 -> 0.24  (+0.16)
  fixed     (4): oos-01, oos-02, oos-03, oos-04
  regressed (0): -
contains_key_facts: 0.56 -> 0.88  (+0.32)
  fixed     (9): ref-01, ref-04, ref-06, shp-02, shp-04, oos-01, oos-02, oos-03, oos-04
  regressed (1): ord-02
```

The headline is good: `contains_key_facts` went from 0.56 to 0.88, with nine cases fixed. The return window is right, the invented shipping policies are gone, and all four out-of-scope questions are declined. `exact_match` rose too, and only on the out-of-scope slice, where it went from 0.00 to 1.00: the model was told to reply with an exact sentence, so exact match is now a meaningful check for those four cases.

If the report stopped at the mean, this change would ship. Two other lines say to look closer. The `orders` slice fell from 1.00 to 0.80, and `regressed` lists one case, `ord-02`. The script prints the three cases still failing:

```text
[ref-02] I bought a speaker three weeks ago. Can I still send it back?
    output:   Yes. Three weeks is inside our 30-day return window, so you can still send it back.
    expected: Yes. Returns are accepted within 30 days of delivery.
    reason:   missing ['30 days']
[war-03] I spilled coffee on my keyboard. Does the warranty cover it?
    output:   Yes, your keyboard is covered by the 12-month warranty. You can start a claim under Account > Orders.
    expected: No. The warranty covers manufacturing defects, not accidental damage such as spills.
    reason:   missing ['accidental damage']
[ord-02] Where is my order? The number is A-10442.
    output:   Sorry, I can only help with questions about orders, refunds, shipping and warranties.
    expected: You can see the status and tracking link for your order under Account > Orders.
    reason:   missing ['Account > Orders']
```

These are three different kinds of failure, and telling them apart is the skill.

**`ord-02` is a regression.** A customer asking where their order is now gets the decline message. Compare the two system prompts: version 1 began its facts with "Order status and tracking are under Account > Orders". The rewrite was built from the policy document, which covers cancelling and changing orders but not where to find their status, and that line was lost. The new rule then did what it was told: the answer was not in the policy, so Helpline declined. "Where is my order?" is among the most common questions any shop receives, so this one regression would have affected more customers than several of the fixes helped. The fix is to restore the line, and exercise 3 does so.

**`war-03` is a failure that was never fixed.** It failed before and fails now, so it appears in neither list from `compare`. The policy text given to the model still does not mention accidental damage. This is a reminder to read the remaining failures and not only the differences.

**`ref-02` is a scorer error.** The answer is correct. It says "30-day return window", and the key fact is the string "30 days". The contains check cannot tell that these mean the same thing. The system is right and the measurement is wrong.

So the true state of version 2 is: one real regression to fix before shipping, one known gap in the policy text, and one case where the scorer needs to accept another phrasing. After those, the score is a fair description of the system.

## What this approach cannot judge yet

The harness is complete enough to use for the rest of the book. The two scorers are not. A contains check has specific blind spots.

- **It is fooled by phrasing.** "30-day" failed above. Accepting alternatives helps (exercise 1), and chapter 5 covers normalising text and other code-based checks properly.
- **It passes wrong answers that contain the right words.** "We do not accept returns, not even within 30 days" contains "30 days". The solutions folder includes a unit test that documents this.
- **It ignores everything except the key facts.** An answer can contain "30 days" and also promise free return shipping that does not exist. A list of forbidden phrases (exercise 2) catches known inventions, never new ones.
- **It cannot judge tone.** Version 1 was told to be friendly and version 2 was not. Whether version 2's answers are curt, or whether "Of course!" before a wrong answer makes things worse, is invisible to a string check.
- **It cannot judge free-form correctness.** For a question such as "My speaker crackles at high volume, what should I do?", good answers share no particular key fact. Someone or something has to read the answer and judge it.
- **Its refusal check is brittle.** The out-of-scope cases pass only because the model was told to use one exact sentence. A real model will sometimes paraphrase it.

The later chapters handle these in turn. Chapter 4 covers building a dataset larger and more representative than 25 hand-written cases. Chapter 5 covers stronger code-based scorers. Chapter 6 covers using a second model as a judge for tone and free-form correctness, and how to check that the judge is right. Chapter 7 covers human review. Chapter 11 covers refusals and multi-turn conversations. Chapter 15 covers how much to trust a difference measured on 25 cases.

## Tool walkthrough: Braintrust

Braintrust is a hosted platform for evaluation and observability. Its Python SDK has an `Eval` entry point that takes the same three things as `run_eval`: data, a task and scores. This section expresses the Helpline eval with it.

The code below was written from Braintrust's documentation, checked in November 2026, and was **not executed for this book**, because running it needs a Braintrust account and API key. Check it against the current documentation before relying on it: https://docs.braintrust.dev/evaluation-quickstart, https://docs.braintrust.dev/evaluate/run-in-code and https://docs.braintrust.dev/evaluate/custom-code.

Setup, per the quickstart: create an account and set `BRAINTRUST_API_KEY` in the environment. The quickstart's install line is `pip install braintrust openai autoevals`; this example imports only `braintrust`. The quickstart also installs the `bt` command-line tool, which runs eval files.

```python
# helpline_eval.py -- written from the Braintrust docs, not executed for this book
from braintrust import Eval

from ch03.helpline import helpline_v2
from ch03.run_baseline import CASES_PATH
from evalkit import load_cases


def exact_match(input, output, expected, metadata):
    return {"name": "exact_match", "score": 1 if output == expected else 0}


def contains_key_facts(input, output, expected, metadata):
    missing = [f for f in metadata["key_facts"] if f.lower() not in output.lower()]
    return {
        "name": "contains_key_facts",
        "score": 0 if missing else 1,
        "metadata": {"missing": missing},
    }


Eval(
    "Helpline",
    experiment_name="helpline-v2",
    data=[
        {"input": c.input, "expected": c.expected, "metadata": {**c.metadata, "tag": c.tags[0]}}
        for c in load_cases(CASES_PATH)
    ],
    task=helpline_v2,
    scores=[exact_match, contains_key_facts],
    metadata={"prompt_version": "v2"},
)
```

The documentation runs such a file with `bt eval helpline_eval.py`, which prints a summary and a link to the experiment in the web interface.

Line by line against the plain-Python version:

| `evalkit` | Braintrust | Notes |
|---|---|---|
| `run_eval(name, ...)` | `Eval(project, experiment_name=...)` | The first argument is the project; each call creates an experiment in it |
| `cases: list[Case]` | `data=[{"input", "expected", "metadata"}, ...]` | Inline rows here; the docs also show `init_dataset(...)` to load a dataset stored in Braintrust |
| task function | `task=` | The same function; it receives the row's `input` |
| `Scorer(case, output) -> Score` | function of `input, output, expected, metadata` returning a dict with `name` and `score` | This shape is from the docs' custom scorer example; the `autoevals` package supplies ready-made scorers such as `ExactMatch` |
| `Score.reason` | `metadata` on the returned score | |
| `Case.tags` | row `metadata` | The experiment table can be grouped by metadata fields, which gives slices |
| `run.save(path)` | automatic | Every experiment is stored |
| `compare(a, b)` | the experiment comparison view | |

What the hosted experiment view adds over `print_report` and `compare`, according to the documentation:

- **A table of every case** with input, output, expected value and scores, which you can filter, sort and group by metadata. This replaces `print_failures` and the by-tag lines, and it is far easier to read 200 outputs in than a terminal.
- **Case-by-case comparison against a baseline experiment.** You select experiments to compare, or set one as the baseline; the docs describe score differences shown on every row with improvements in green and regressions in red, sorting by regressions, and a diff mode for the outputs. This is `compare` with the outputs side by side.
- **A trace for every case**, showing the steps inside the task with timing and token usage, once the model calls are traced. `evalkit` records only the final output and the latency.
- **Durable, shared history.** Experiments are stored permanently with their metadata, and anyone on the team can open the link. This replaces JSON files in a `runs/` folder.
- **A place for non-engineers.** The support lead can read outputs and mark them without running Python. The documentation also describes human review and assigning rows to reviewers.

What it does not change: the 25 cases, the choice of key facts, the grouping of failures by cause, and the judgement that `ref-02` was a scorer error were all human work, and still are.

One practical difference to know about. `compare` in `evalkit` matches cases by `id`. Braintrust's documentation says comparison aligns test cases across experiments, and a note in it says rows show blank comparisons when inputs do not match exactly between experiments. Keep inputs stable between the runs you want to compare.

Braintrust is one option. Langfuse and LangSmith offer the same data, task and scorer structure with their own SDKs, and promptfoo expresses a similar eval as a YAML file run from the command line. The eval you built in this chapter maps onto any of them, as the table in chapter 2 showed.

## Common mistakes

- **Using exact match on free text.** It scores wording, not correctness. Keep it for labels, numbers and fixed strings.
- **Looking only at the mean.** The change in this chapter raised the mean by 0.32 and broke the most common customer question. Always read the `regressed` list and the slices.
- **Reading only the differences.** `war-03` failed before and after, so no comparison mentions it. Read the remaining failures as well.
- **Assuming every failure is the system's fault.** `ref-02` was a scorer error. When a failure looks wrong, fix the scorer or the case, and record that you did.
- **Loosening a scorer until the number looks good.** Fixing a scorer because it is wrong is legitimate. Loosening it because the score is disappointing is not. The test is whether you would make the same change if it lowered the score.
- **Changing cases and system at the same time.** If you edit the dataset and the prompt between two runs, you cannot tell which caused the change. Re-run the baseline on the new cases first.
- **Unstable or duplicate case ids.** Comparison lines runs up by id. Renumbering cases silently breaks it.
- **Not saving runs.** Without the baseline file there is nothing to compare with, and re-running the old version later may not reproduce it if the model has changed.
- **Letting a crash vanish.** A task error is a failed case. Check the "task errors" line and do not exclude errored cases from the metric.
- **Building a framework before reading any outputs.** The fifteen-line loop found two real problems. Add structure when the loop's limits start to cost you.

## Summary

An eval harness is a loop with structure around it. A `Case` holds an input, an expected output, tags and metadata, and lives in a JSON Lines file. A scorer is a function from a case and an output to a `Score` with a name, a value and a reason. `run_eval` calls the task function on every case, records crashes as failures, applies every scorer and returns a `RunResult`. The run can report a mean per scorer, the same mean per slice, and the list of failures. It can be saved to a file and compared with another run, case by case, to list what was fixed and what regressed.

On 25 Helpline cases, exact match scored 0.08 and a contains check scored 0.56 on the same outputs. Exact match is nearly useless for free text because it accepts one wording among many correct ones. Reading the contains failures showed one cause behind ten of the eleven: the prompt lacked the real policy. A rewritten prompt raised the score to 0.88 and fixed nine cases. It also regressed one, the order-status question, because a line was lost in the rewrite, and the comparison and the `orders` slice exposed it. Of the three remaining failures, one was the regression, one was never fixed and one was a scorer error.

String checks cannot judge tone or the correctness of free-form answers. The harness stays; the scorers get better in the chapters that follow.

## Terms introduced

- **task function**: a function that takes one case's input, runs the system under test and returns its output.
- **harness**: the code that runs a task function over a set of cases, applies scorers and collects the results into a run.
- **exact match**: a scorer that passes only when the output is identical to the expected output.
- **contains check**: a scorer that passes when a required piece of text appears somewhere in the output.
- **tag / slice**: a tag is a label on a case describing what kind of case it is, and a slice is the subset of cases sharing a tag, on which a metric can be computed separately.
- **run comparison**: lining up two runs over the same cases to report the change in each metric and which cases were fixed or regressed.

## Interview questions

**1. Describe the minimum components of an eval harness.**
A way to load cases (input, expected output, id, tags); a task function that runs the system under test on one input; scorers, each a function from case and output to a named score with a reason; a runner that loops over cases, records exceptions as failures and applies every scorer; a report with a metric per scorer and per slice; and a way to save a run and compare two runs case by case. All of that fits in about 200 lines.

**2. When is exact match an appropriate scorer?**
When the output is constrained to a small set of valid values: classification labels, yes or no, numbers, identifiers, or a fixed string the system was instructed to produce verbatim. For free text it is nearly useless, because many differently worded outputs are correct and it accepts one. Its score then reflects whether the model guessed the reference wording.

**3. A prompt change raised your eval's mean from 0.56 to 0.88. Do you ship it?**
Not on the mean alone. I check the list of regressed cases and the per-slice metrics, because an overall gain can hide a category that got worse. I read the regressed outputs to see how serious they are and how common that kind of input is in real traffic. I also read the cases that still fail, since those do not show up in a comparison. If there is a regression on a frequent question, I fix it and re-run before shipping.

**4. How should a harness treat a case where the task raises an exception?**
As a failed case that is recorded, not as a reason to stop. The runner catches the exception, stores the error message, gives the case a score of zero for each scorer and carries on, so one timeout does not hide the other results. The report should show the number of task errors separately so that infrastructure problems are distinguishable from quality problems.

**5. What are the weaknesses of a contains check?**
It fails correct answers that phrase the fact differently, such as "30-day" for "30 days". It passes wrong answers that happen to include the string, including negations. It ignores everything else in the output, so invented extra claims go unnoticed, and it says nothing about tone or completeness. It is a reasonable first scorer for factual answers when combined with reading the failures.

**6. Why slice eval results by tag?**
An overall mean hides where failures concentrate. Slicing by topic, customer type or difficulty shows which categories are weak and reveals a regression in one category that an overall improvement would mask. The caveat is that slices are small, so one case can move a slice's number a long way; I treat sliced numbers as pointers to the cases to read.

**7. You find a failing case where the output is correct. What do you do?**
It is a scorer or reference error. I fix the scorer or the case, for example by accepting an alternative phrasing, note the change, and re-run the baseline as well as the candidate so that both are measured with the same scorer. I would not loosen a scorer just to improve a number; the change has to be one I would make even if it lowered the score.

**8. What does a hosted eval platform add to a home-made harness?**
Stored, shareable experiments with history; a filterable table of every case's output and scores; side-by-side comparison with a baseline, including output diffs; a trace for each case; and an interface that domain experts can use to review outputs. It does not add the cases, the definition of a correct answer or the analysis of failures, which remain the team's work.

## Exercises

Solutions are in `code/ch03/solutions/`.

1. **Accept alternative phrasings.** Write a scorer `contains_any_of` in which each key fact may be either a string or a list of acceptable alternatives. Give case `ref-02` the alternatives `["30 days", "30-day"]` and run it on version 2. Which cases still fail? (Solution: `ex1_any_of.py`.)
2. **Forbidden claims.** Write a scorer `no_forbidden_claims` that fails any output containing a phrase from a list of statements that contradict policy, such as "14 days", "worldwide" and "same-day". Run it on both versions. Then name one invented claim it could never catch. (Solution: `ex2_forbidden.py`.)
3. **Fix the regression.** Create a version 3 system prompt that restores the line about order status, run the eval and compare it with the saved version 2 run. Confirm that `ord-02` is fixed and nothing regressed. Offline you will need to extend the scripted replies for version 3, as the solution does. (Solution: `ex3_fix_regression.py`; run `ch03.run_baseline` and `ch03.run_candidate` first.)
4. **Test your scorers.** Write pytest unit tests for `exact_match` and `contains_key_facts`: that exact match fails on a missing full stop, that the contains check ignores case and needs every fact, and one test that documents how a negated sentence fools it. (Solution: `test_scorers.py`; run with `python -m pytest ch03/solutions/test_scorers.py -q`.)
5. **Make the task crash.** Wrap `helpline_v1` in a function that raises `TimeoutError` for any question containing "warranty", run the eval and look at the report. Check how the errored cases are counted in the mean and where the error text is stored on the `CaseResult`. There is no solution file; it takes five lines.
