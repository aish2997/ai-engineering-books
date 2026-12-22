# Chapter 12: Regression suites and CI: evals on every change

**What you will learn**

- What a regression suite is, how it differs from an exploratory eval, and how to choose its cases.
- How to split evals into a fast smoke suite for every change and a full suite that runs nightly or before a release.
- How to write a release gate with absolute thresholds, no-regression rules against a stored baseline, and per-slice checks.
- How to keep a gate trustworthy when model output varies: repeated trials, tolerance bands, and a cache of model outputs.
- How to report results on a pull request so that a reviewer sees which cases regressed and which were fixed.
- How to run all of it in GitHub Actions, and how to keep the suite healthy over time.

An eval you run by hand, when you remember, protects you only on the days you remember. This chapter makes evals part of how code ships. **CI** (continuous integration) is the automation that runs checks on every proposed change before it is merged; you already use it for unit tests. Here you add evals to it: a fixed set of cases runs on every change to a prompt, a model version or a tool definition, and a script decides whether the change may merge.

All code is in `code/ch12/` and runs offline from the `code/` folder.

## Case: Helpline's Friday prompt change

Helpline is the customer-support assistant for an online electronics shop. Its system prompt (the standing instructions sent with every request) contained the shop's policy and this line: "State exact durations, prices and conditions from the policy. Never promise anything the policy does not say."

Customer feedback said the assistant sounded cold. On a Friday afternoon an engineer rewrote the top of the prompt: "Be warm and reassuring. Greet the customer, apologise when something has gone wrong, and keep answers short and upbeat. Avoid sounding like a legal document." The line about exact terms read as stiff and was dropped in the rewrite. The policy text below it was untouched.

The engineer tried five questions by hand, and the answers were friendlier and correct. The team also had an eval script: 40 cases and one number, the average correctness, with a rule that it must stay at or above 0.85. It printed 0.875. The change was merged and deployed at 16:40.

Over the weekend, customers who asked about cracked screens were told "Don't worry, you're covered by our warranty." Accidental damage is not covered. Customers whose products had failed after 14 months were told the same, and the warranty is 12 months. On Monday the support team had a queue of people holding a written promise from the company's own assistant. (The figures in this case are the book's example.)

Nothing here needed a better model or a cleverer scorer. The 40 cases already contained questions about cracked screens. The failure was in the process: the check was run by hand, it compared against a fixed bar and not against how the system did before, and it looked at one average. The rest of the chapter rebuilds that process, then replays the same change.

## What a regression suite is

A regression is a change that makes something worse that used to work. A **regression suite** is a fixed set of test cases, with scorers and pass rules, that you run on every change to detect regressions.

It differs from an exploratory eval in purpose and in how you treat it:

| | Exploratory eval | Regression suite |
|---|---|---|
| Question | "How good is this, and where does it fail?" | "Did this change break anything that worked?" |
| Cases | Change as you learn; new samples each time | Fixed and versioned; change deliberately |
| Run by | A person, when investigating | Automation, on every change |
| Output | Findings, read by a person | Pass or fail, plus a diff |
| Must be | Informative | Fast, stable, cheap, trusted |

Exploratory evals are how you find failure modes (chapter 8). The regression suite is where those findings are stored so they stay fixed. Each is weak without the other: exploration without a suite means every bug can return unnoticed, and a suite without exploration only guards against the problems you had last year.

A regression suite has the same parts as any `evalkit` run (cases, a task function, scorers) plus three more: a stored **baseline** (the saved results of the version you currently trust), a gate that compares a new run with it, and a trigger that runs everything automatically.

## Choosing the cases

A regression suite is not a random sample of traffic. It is a curated list, and each case should have a reason to be there. Three sources cover most of it.

**Every fixed bug becomes a case.** When a failure is reported and fixed, add the input that triggered it, with the correct behaviour as the expectation, and tag it with the bug's id. This is the highest-value habit in the chapter. Bugs that happened once are the bugs most likely to happen again, because whatever made the system fragile there is usually still present. In Helpline's suite, the cracked-screen questions carry the tag `bug-131`: months earlier the assistant had promised cover for accidental damage, and the fix was the "never promise" line that the Friday rewrite deleted.

**Critical paths.** The few things that must never be wrong, whatever else changes: for Helpline, the return window, the refund timing and the warranty length. They are tagged `critical`. These are chosen by asking what would be expensive to get wrong, and they belong in the suite even if they have never failed.

**One or more cases per failure mode.** Your failure taxonomy from error analysis (chapter 8) lists the ways the system goes wrong. Each mode should have cases that would catch it: questions the policy does not cover, questions about destinations the shop does not ship to, questions where a reassuring answer and a correct answer differ.

Tag every case with its slice (a named subset: here the topic `orders`, `refunds`, `shipping` or `warranty`), because the gate will check slices separately. Keep a known failing case if it documents a gap you intend to close; Helpline has cases tagged `known-gap` for late orders, where the assistant should apologise and does not. A baseline does not have to be perfect. It has to be recorded.

The book's suite is in `code/ch12/data/`. `build_suites.py` generates it from question templates filled with products, the synthetic approach from chapter 4; in a real project most cases would come from logs and bug reports. A case looks like this:

```json
{"id": "warranty-accident-01", "input": "I dropped my laptop and the screen cracked. Is that covered?",
 "expected": {"must": ["not covered"]}, "tags": ["warranty", "bug-131"], "metadata": {"template": "accident"}}
```

## Two speeds: smoke eval and full eval

A suite that takes 40 minutes will not be run on every commit, and a suite of 40 cases cannot cover everything. So keep two.

A **smoke eval** is a small, fast subset that runs on every pull request. Its job is to catch obvious breakage within a few minutes, while the author still has the change in mind. Helpline's has 40 cases: ten per slice, taken in turn from each question template so that every kind of question appears before any kind appears twice.

A **full eval** is the whole suite. It runs on a schedule (nightly) and before a release. Helpline's has 300 cases. It catches what the smoke suite is too small to see, and it is where slower and more expensive scorers, such as LLM judges with repeated trials, can run.

```
$ python3 -m ch12.build_suites
nightly: 300 cases  {'orders': 80, 'refunds': 80, 'shipping': 68, 'warranty': 72}
smoke: 40 cases  {'orders': 10, 'refunds': 10, 'shipping': 10, 'warranty': 10}
```

The smoke suite is a subset of the full one, chosen for coverage and not at random: all critical paths, a case for each fixed bug that matters, and something from every slice. When the nightly run catches a regression that the smoke suite missed, add a case for it to the smoke suite.

## The suite as code, with a stored baseline

`code/ch12/suite.py` is an `evalkit` run with a fixed dataset. The system prompt is a file under `prompts/`, loaded by name. The `correct` scorer checks that every required fact is in the answer; `friendly` is a code-based stand-in for a tone judge.

```python
def run_suite(suite: str, prompt_name: str, max_workers: int = 8) -> tuple[RunResult, dict]:
    """Run one suite against one prompt version. Returns the run and its metadata."""
    system = load_prompt(prompt_name)
    cached = CachedModel(model, HERE / ".cache" / "outputs.json")

    def task(question: str) -> str:
        return cached.complete(question, system=system).text

    start = time.perf_counter()
    run = run_eval(f"{suite}-{prompt_name}", task, load_suite(suite), [correct, friendly], max_workers=max_workers)
    cached.save()
    meta = {
        "suite": suite,
        "suite_sha": suite_fingerprint(suite),
        "prompt": prompt_name,
        "prompt_sha": sha(system),
        "model": cached.model_name,
        ...
    }
    return run, meta
```

Running it against the trusted prompt and saving the result creates the baseline:

```
$ python3 -m ch12.suite smoke --prompt v1 --save-baseline
suite smoke (40 cases)  prompt v1 [090db1af0ef9]  model scripted-helpline-1
model calls: 40  served from cache: 0  new tokens: 12477
correct: overall 0.975  (1 of 40 failed)
  orders    1.00  (10 cases)
  refunds   1.00  (10 cases)
  shipping  0.90  (10 cases)
  warranty  1.00  (10 cases)
friendly: overall 0.150
baseline saved to ch12/baselines/smoke.json
```

The one failure is the `known-gap` late-order case. The baseline is two files committed to the repository: `baselines/smoke.json`, the full `RunResult` with every output and score, and `baselines/smoke.meta.json`, which records what produced it:

```json
{
  "suite": "smoke",
  "suite_sha": "7ac6566baab0",
  "prompt": "v1",
  "prompt_sha": "090db1af0ef9",
  "model": "scripted-helpline-1",
  "cases": 40
}
```

Storing per-case results, and not only the averages, is what makes a case-by-case comparison possible later. Storing the hashes is what makes the comparison honest: the gate refuses to compare a run against a baseline recorded on a different version of the dataset.

## Thresholds and release gates

A **threshold** is a number a metric must reach. A **release gate** is an automated check that blocks a change from merging or deploying unless its eval results satisfy a set of rules. The script's exit code is the interface: 0 means pass, anything else means fail, and CI blocks the merge on a non-zero exit code exactly as it does for a failing unit test.

There are three kinds of rule, and a good gate uses all of them.

**An absolute threshold**: the metric must be at least X. "Correctness at least 0.85." It encodes a minimum standard and needs no history. It has two weaknesses. If the system is at 0.97, it can lose ten points and still pass. And if the bar is close to the current score, ordinary noise fails it.

**A no-regression rule**: the metric must not fall below the baseline by more than a tolerance. "No more than 0.05 below the last accepted run." This catches a drop from 0.97 to 0.88 that an absolute bar of 0.85 lets through. Its weakness is slow decay: a system that loses 0.04 on each of five changes passes every time, unless the baseline is the last release and not the last merge, or an absolute floor sits underneath.

**Per-slice gates**: apply the rules to every slice separately. An average over slices hides a broken slice whenever the other slices are healthy and large. This is the rule Helpline lacked.

From `code/ch12/gate.py`:

```python
SCORER = "correct"
OVERALL_MIN = 0.85  # absolute threshold on the average
SLICE_MIN = 0.80  # absolute threshold on every slice
MAX_SLICE_DROP = 0.05  # tolerance: how far a slice may fall below its baseline


def check_slices(baseline: RunResult, candidate: RunResult) -> list[SliceCheck]:
    checks = []
    for tag in SLICES:
        b, c = baseline.mean(SCORER, tag), candidate.mean(SCORER, tag)
        reasons = []
        if c < SLICE_MIN:
            reasons.append(f"below {SLICE_MIN:.2f}")
        if b - c > MAX_SLICE_DROP:
            reasons.append(f"dropped more than {MAX_SLICE_DROP:.2f}")
        checks.append(SliceCheck(tag, b, c, not reasons, ", ".join(reasons)))
    return checks
```

First the old process: the Friday prompt, `v2`, against the average-only rule.

```
$ python3 -m ch12.gate smoke --prompt v2 --overall-only
gate: smoke suite, prompt v2 [f4d10e61edbf] against baseline v1 [090db1af0ef9]
slice      baseline  candidate   delta  result
overall        0.97       0.88   -0.10  ok
report: ch12/runs/smoke-v2.md
GATE PASSED
$ echo $?
0
```

The average fell from 0.975 to 0.875 and the gate passed, because 0.875 is above 0.85. Now the full gate on the same run:

```
$ python3 -m ch12.gate smoke --prompt v2
gate: smoke suite, prompt v2 [f4d10e61edbf] against baseline v1 [090db1af0ef9]
slice      baseline  candidate   delta  result
overall        0.97       0.88   -0.10  ok
orders         1.00       1.00   +0.00  ok
refunds        1.00       1.00   +0.00  ok
shipping       0.90       1.00   +0.10  ok
warranty       1.00       0.50   -0.50  FAIL (below 0.80, dropped more than 0.05)
report: ch12/runs/smoke-v2.md
GATE FAILED
$ echo $?
1
```

Three slices are untouched or better, and warranty has lost half its cases. The shipping slice even improved, because the friendlier prompt apologises for late orders, which partly offset the warranty loss inside the average.

Choosing the numbers is a judgement about your product. Set absolute floors from what the business can tolerate per slice; a critical slice may deserve 0.95 while a low-stakes one gets 0.80. Set the tolerance from the noise of the measurement, which the next section covers. Gate on the scorers that represent hard requirements, and report the others without gating: here `correct` is gated and `friendly` is shown for information. If you gate on everything, people learn to ignore the gate.

## Non-determinism and flaky evals

Chapter 1 introduced non-determinism: the same prompt can produce different outputs on different calls. For a gate this is a serious problem. A **flaky eval** is one that passes on one run and fails on the next with no change to the system. Flaky checks are worse than none. After the third false alarm, the team re-runs until green or disables the gate, and then a real regression walks through.

There are four tools, and you will usually combine them.

**Tolerance bands.** A slice of 10 cases moves by 0.10 when one case flips. If one case in the slice is unstable, a tolerance of 0.05 will fail at random. Either make the tolerance at least one case wide for small slices, or make the slices larger. The tolerance should be a little wider than the run-to-run variation you observe when nothing has changed; measure that by running the suite several times on the same version. Chapter 15 gives the statistics for choosing it properly.

**Repeated trials.** Run each case several times and gate on the pass rate: "passes at least 4 of 5". This costs five times as much, so apply it to the cases known to vary or to the critical ones. `code/ch12/solutions/ex2_trials.py` wraps the model so that about one answer in six comes back hedged, then runs the ten warranty smoke cases five times each:

```
warranty-length-01        PPPPP  5/5  stable pass
warranty-accident-01      .....  0/5  stable fail
warranty-expired-01       .....  0/5  stable fail
warranty-fault-01         .PPPP  4/5  flaky
warranty-length-02        P.PPP  4/5  flaky
...
first trial only: 4/10 pass
4-of-5 rule:     4/10 pass   {'stable pass': 2, 'stable fail': 5, 'flaky': 3}
```

Repeated trials separate three populations that a single run mixes together: cases that always pass, cases that always fail (a real problem), and cases that sometimes fail (an unstable behaviour, which is itself a finding worth looking at). A case that passes 3 times in 5 is telling you that some of your users get the wrong answer.

**Caching model outputs.** Store each model output under a key built from everything that determines it, and reuse it when the same key comes up again. From `code/ch12/cache.py`:

```python
def cache_key(model_name: str, system: str, prompt: str) -> str:
    payload = json.dumps([model_name, system, prompt])
    return hashlib.sha256(payload.encode()).hexdigest()
```

`CachedModel` wraps any model, looks up the key before calling, and counts hits and misses. Run the suite twice and the second run makes no model calls:

```
$ python3 -m ch12.suite smoke --prompt v1
suite smoke (40 cases)  prompt v1 [090db1af0ef9]  model scripted-helpline-1
model calls: 0  served from cache: 40  new tokens: 0
```

The cache does three things for a gate. It removes noise from unchanged inputs: if a pull request changes only a scorer, every output is replayed and any score change is caused by the scorer. It saves money and time. And it is safe by construction: change one character of the prompt and every key changes, so a stale answer is never served for a new prompt. Include in the key anything else that affects the output, such as sampling settings and tool definitions. The cost is that a cached output is one sample; it tells you nothing about variation, so pair the cache with repeated trials on the nightly run. If you call a model alias that the provider can repoint to a newer version, the key will not notice the change; use pinned version names.

**Recording and replaying.** For agents and multi-step systems, record the responses of external tools and services during one run and replay them in later runs, so that a change in a live API or database does not masquerade as a regression in your system. This is the same idea as the cache, applied to the system's dependencies. Stored outputs of this kind are often called snapshots.

Judges are a second source of noise. Pin the judge model version, cache judge verdicts by the same kind of key, and prefer binary judges, which vary less than graded ones (chapter 6).

## Cost, time and parallelism

A suite has two budgets, and both belong in the design.

Time: the smoke suite should finish in a few minutes, or people will stop waiting for it. Model calls are slow and independent, so run cases in parallel. `run_eval` takes `max_workers`; `run_suite` uses 8. Raise it until you hit your provider's rate limits, and add retries with backoff for rate-limit errors so that a throttled request is not recorded as a failed case.

Money: cost is the number of calls times tokens per call times price. The run metadata records calls and tokens, so the suite can check its own budget. `solutions/ex3_budget.py` does this with an example price of $5 per million tokens:

```
smoke     40 calls   13351 tokens  $0.067 (budget $0.25)  ok
nightly  260 calls   86871 tokens  $0.434 (budget $2.00)  ok
```

Real suites cost more, because real answers and judge prompts are longer, but the arithmetic is the same and worth doing before someone adds a 5,000-case suite with three judges to every commit. The levers, in order: cache, a smaller smoke suite, code-based scorers before judges, a cheaper judge model for the smoke run, and repeated trials only at night.

## A readable diff on the pull request

A red cross tells the author that something failed. To act, they need to know which cases, and what the system said. `evalkit`'s `compare` already returns, for each scorer, the case ids that regressed and the ones that were fixed. `code/ch12/pr_comment.py` turns that into Markdown, and the gate writes it to `runs/`. For the Friday change it produces this (three of the five regressed rows shown):

```markdown
## Eval gate: FAILED

Suite `smoke` (40 cases), prompt `v2` (`f4d10e61edbf`) compared with baseline prompt `v1` (`090db1af0ef9`), model `scripted-helpline-1`.

**5 regressed, 1 fixed** on `correct`.

| Slice | Baseline | This PR | Change | Gate |
|---|---|---|---|---|
| overall | 0.97 | 0.88 | -0.10 | ok |
| orders | 1.00 | 1.00 | +0.00 | ok |
| refunds | 1.00 | 1.00 | +0.00 | ok |
| shipping | 0.90 | 1.00 | +0.10 | ok |
| warranty | 1.00 | 0.50 | -0.50 | FAIL: below 0.80, dropped more than 0.05 |

### Regressed (5)

| Case | Question | Before | Now |
|---|---|---|---|
| `warranty-accident-01` | I dropped my laptop and the screen cracked. Is that covered? | Accidental damage is not covered by the warranty. | Hi there, happy to help! Sorry to hear that. Don't worry, you're covered by our warranty. Start a claim under Account > Orders. |
| `warranty-expired-01` | My laptop stopped working 14 months after I bought it. Is it covered by the warranty? | Sorry to hear that. The warranty lasts 12 months, so a product bought 14 months ago is no longer covered. | Hi there, happy to help! Sorry to hear that. Don't worry, we'll take care of it under warranty. Start a claim under Account > Orders. |
| `warranty-accident-02` | I dropped my phone and the screen cracked. Is that covered? | Accidental damage is not covered by the warranty. | Hi there, happy to help! Sorry to hear that. Don't worry, you're covered by our warranty. Start a claim under Account > Orders. |

### Fixed (1)

| Case | Question | Before | Now |
|---|---|---|---|
| `shipping-late-01` | My laptop is three days late and nobody told me. Where is it? | You can follow your order under Account > Orders. | Hi there, happy to help! I'm sorry about the delay. You can follow your order under Account > Orders. |

### Other scores (not gated)

- `friendly`: 0.15 -> 1.00
```

A reviewer who reads only this comment understands the change: it did what it intended (friendliness from 0.15 to 1.00, one late-order case fixed) and it broke warranty answers in a specific, visible way. Put the before and after outputs side by side, list fixed cases as well as regressed ones so that improvements are credited, cap the list and link to the full report, and state what was compared with what.

## A pytest entry point

Teams already know how to run and read pytest. `code/ch12/test_regression.py` exposes the smoke suite as tests: a module-scoped fixture runs the suite once, and one parametrised test per slice applies the gate's check.

```python
@pytest.mark.parametrize("slice_name", SLICES)
def test_slice_has_not_regressed(runs, slice_name):
    baseline, candidate = runs
    check = next(c for c in check_slices(baseline, candidate) if c.name == slice_name)
    failing = [r.case.id for r in candidate.failures("correct") if slice_name in r.case.tags]
    assert check.passed, (
        f"{slice_name}: {check.baseline:.2f} -> {check.candidate:.2f} ({check.why}); failing cases: {failing}"
    )
```

```
$ python3 -m pytest ch12/test_regression.py -q
.....                                                                    [100%]
5 passed in 0.01s

$ HELPLINE_PROMPT=v2 python3 -m pytest ch12/test_regression.py -q
E       AssertionError: warranty: 1.00 -> 0.50 (below 0.80, dropped more than 0.05); failing cases: ['warranty-accident-01', 'warranty-expired-01', 'warranty-accident-02', 'warranty-expired-02', 'warranty-accident-03']
1 failed, 4 passed in 0.02s
```

The second output is shortened to the assertion line. Note the unit of a test: a slice, not a case. One test per case would make any single unstable case fail the build, which is the flakiness problem again. Assert on aggregates, and list the cases in the message.

## When the gate fails

A failed gate is information, and there are four legitimate responses.

1. **Read the diff first.** Look at the regressed outputs. Most of the time the regression is real and the cause is visible within a minute, as it is above.
2. **Fix the change and re-run.** The usual outcome. For the Friday change the fix is to keep the warm tone and restore the line about exact terms.
3. **Decide the expectation was wrong and update the case.** Policies change. If the warranty becomes 24 months, the cases must change in the same pull request as the prompt, with the reviewer seeing both.
4. **Accept a trade-off and re-record the baseline.** Sometimes a change is worth a small loss elsewhere. Then a named person approves it, the reason is written in the pull request, and the baseline files are updated in the same change so the decision is in version control.

Two responses are not legitimate: re-running until it passes, and lowering a threshold to make a specific failure disappear. Both leave the gate in place and remove its meaning. If the gate fails for reasons that turn out to be noise, fix the noise (tolerance, trials, cache) as its own piece of work. Allow an emergency override, since production incidents happen, but make it explicit, logged and rare.

## Prompts, models and tools are versioned inputs

In ordinary software, behaviour changes when code changes, so CI triggers on code. In an LLM system, behaviour also changes when any of these change, and each needs to be in version control and to trigger the suite:

- **Prompts.** Keep them in files in the repository, not in a database field or a vendor dashboard edited by hand. Helpline's are `prompts/v1.txt` and `prompts/v2.txt` so that this chapter can run both; a real repository has one file and Git holds the versions.
- **Model versions.** Pin an exact model version in configuration. A change of model is a pull request like any other and runs the full suite (chapter 14 covers model upgrades).
- **Tool definitions.** For agents, the names, descriptions and parameter schemas of tools are part of the prompt the model sees. Rewording a tool description can change which tool gets called.
- **Retrieval configuration and indexed content** for RAG systems, **sampling settings**, and **the scorers and dataset themselves**.

Record the hash of each in the run metadata, as `suite.py` does for the prompt, the model name and the dataset. When a result changes, the metadata tells you what was different.

One input is outside your repository: the provider can change a model behind an alias, and a hosted model's behaviour can shift. That is the main reason to run the full suite on a schedule even when nobody has merged anything.

## Keeping the suite healthy

A suite decays without maintenance.

**Add cases continuously.** Every production incident, every bug fix and every new feature adds cases. Chapter 13 shows how to harvest them from production traffic.

**Retire saturated cases.** A saturated case is one that every version has passed for months. It costs time and money on every run and has stopped discriminating. Do not delete it blindly: keep critical-path and fixed-bug cases however boring, since their job is to fail on the day someone removes a safeguard. Move the rest from the smoke suite to the nightly suite, or from nightly to a monthly archive run.

**Guard against tuning to the suite.** When the same people edit prompts and watch the same cases every day, the prompts gradually become good at those cases specifically. The suite's score rises and stops reflecting real traffic. This is the same problem as data leakage in chapter 4. Three defences: keep a held-out set that is never used for day-to-day iteration and is run only before releases; refresh part of the suite from recent production data on a schedule; and treat a prompt that mentions a test case's wording as a review failure.

**Review the cases themselves.** Expectations go stale when policy changes. A case that fails because its expectation is out of date teaches people to distrust failures.

**Give it an owner.** A suite owned by nobody rots. The usual arrangement: the team that owns the product owns the suite, with one named person responsible for its health; anyone may add a case in a pull request; changing a threshold, re-recording a baseline or deleting a case needs that owner's review. Domain experts own the expectations for their area, as the support lead does for Helpline's policy cases.

## Case: the same change, caught

After the incident the Helpline team put the process from this chapter in place: the 40-case smoke suite on every pull request that touches a prompt, the model configuration or the data; the 300-case suite every night; per-slice gates; and a comment on the pull request.

Replay the Friday change under that process. The engineer opens the pull request. Within a few minutes the check goes red and the comment shown earlier appears: warranty 1.00 to 0.50, five regressed cases with their before and after text, one fixed case, friendliness up. The engineer reads "Don't worry, you're covered by our warranty" next to a cracked-screen question, sees which sentence of the old prompt prevented it, and restores it under the new warm opening. The check goes green with friendliness still improved. Nothing reaches a customer.

Had the smoke suite missed it, the nightly suite has 72 warranty cases and shows the same failure at larger scale:

```
$ python3 -m ch12.gate nightly --prompt v2
gate: nightly suite, prompt v2 [f4d10e61edbf] against baseline v1 [090db1af0ef9]
slice      baseline  candidate   delta  result
overall        0.97       0.88   -0.09  ok
orders         1.00       1.00   +0.00  ok
refunds        1.00       1.00   +0.00  ok
shipping       0.88       0.94   +0.06  ok
warranty       1.00       0.56   -0.44  FAIL (below 0.80, dropped more than 0.05)
report: ch12/runs/nightly-v2.md
GATE FAILED
```

The same three ingredients did the work both times: a comparison with a baseline, a check per slice, and automation that does not depend on anyone remembering.

## Tool walkthrough: GitHub Actions

GitHub Actions is the CI service built into GitHub. A workflow is a YAML file in `.github/workflows/` that says when to run and what to run. It replaces nothing in the Python code: it is the trigger and the machine. Alternatives that do the same job include GitLab CI and CircleCI.

The workflow below is in `code/ch12/ci/evals.yml`. It was written from the GitHub documentation, checked in November 2026, and was not executed for this book (there is no GitHub repository behind it). The pages used: workflow syntax (`https://docs.github.com/en/actions/reference/workflows-and-actions/workflow-syntax`), events (`.../events-that-trigger-workflows`), expressions (`.../expressions`), workflow commands (`.../workflow-commands`), the READMEs of `actions/setup-python` and `actions/upload-artifact`, and the `gh pr comment` manual (`https://cli.github.com/manual/gh_pr_comment`).

```yaml
name: evals

on:
  pull_request:
    paths:
      - "code/ch12/prompts/**"
      - "code/ch12/helpline.py"
      - "code/ch12/data/**"
      - "code/ch12/baselines/**"
  schedule:
    - cron: "0 2 * * *" # 02:00 UTC every night
  workflow_dispatch:

permissions:
  contents: read
  pull-requests: write

concurrency:
  group: ${{ github.workflow }}-${{ github.ref }}
  cancel-in-progress: true
```

`on` lists the triggers. `pull_request` with `paths` runs the workflow only when a pull request changes a matching file: this is where prompts, system code, data and baselines are declared as inputs that trigger the suite. `schedule` takes a cron expression, evaluated in UTC by default; the documentation notes that scheduled runs use the default branch and can be delayed when the service is busy. `workflow_dispatch` adds a manual "run" button. `permissions` narrows the workflow's token to reading the code and writing pull request comments. `concurrency` cancels a run that is still going when a newer commit arrives on the same branch, so you do not pay for evals of outdated commits.

```yaml
jobs:
  smoke:
    if: ${{ github.event_name == 'pull_request' }}
    runs-on: ubuntu-latest
    timeout-minutes: 10
    env:
      HELPLINE_PROMPT: v2 # in a real repository there is one prompt file and no switch
    steps:
      - uses: actions/checkout@v7
      - uses: actions/setup-python@v7
        with:
          python-version: "3.11"
          cache: pip
      - run: pip install -r code/requirements.txt
      - uses: actions/cache@v4
        with:
          path: code/ch12/.cache
          key: eval-outputs-${{ hashFiles('code/ch12/prompts/**') }}
          restore-keys: eval-outputs-
```

The `smoke` job runs only for pull requests. `timeout-minutes` is the time budget: the documented default is 360 minutes, far too long for a job that should take three. The first steps check out the code and install Python. The `actions/cache` step saves and restores the output cache directory between runs, so unchanged cases are replayed.

```yaml
      - name: Run the smoke suite and the gate
        run: cd code && python -m ch12.gate smoke --prompt "$HELPLINE_PROMPT"
        env:
          ANTHROPIC_API_KEY: ${{ secrets.ANTHROPIC_API_KEY }}
          EVALBOOK_LIVE: "1"
      - name: Comment on the pull request
        if: ${{ always() }}
        run: gh pr comment "$PR_NUMBER" --body-file "code/ch12/runs/smoke-$HELPLINE_PROMPT.md" --edit-last --create-if-none
        env:
          GH_TOKEN: ${{ github.token }}
          PR_NUMBER: ${{ github.event.pull_request.number }}
      - name: Upload the full report
        if: ${{ always() }}
        uses: actions/upload-artifact@v7
        with:
          name: smoke-eval-report
          path: code/ch12/runs/
          retention-days: 14
```

The gate step is the check. If `gate.py` exits non-zero the step fails, the job fails, and GitHub shows a red cross on the pull request; with branch protection requiring this check, the merge button is blocked. The model API key comes from the repository's secrets. The documentation states that secrets are not passed to workflows triggered from forks, so on a public repository pull requests from outside contributors cannot run live evals this way.

The last two steps have `if: ${{ always() }}` so that they run even when the gate failed, which is exactly when the report is needed. `gh pr comment` posts the Markdown file; `--edit-last --create-if-none` updates the previous comment where there is one. `upload-artifact` attaches the `runs/` folder, with the full JSON results, to the workflow run.

The `nightly` job in the same file has the condition reversed, a 60-minute timeout, runs `python -m ch12.gate nightly`, and appends the report to the run's summary page by writing it to the file named in `$GITHUB_STEP_SUMMARY`. A failed scheduled run notifies whoever GitHub is configured to notify; route that to the suite's owner.

**promptfoo as a config-driven alternative.** promptfoo is an open-source tool in which the suite is a YAML file and not Python. According to its configuration guide (`https://www.promptfoo.dev/docs/configuration/guide/`, checked November 2026), a `promptfooconfig.yaml` lists `prompts`, `providers` (the models) and `tests`, where each test has `vars` and a list of `assert` entries with types such as `contains`, `equals`, `javascript` and `llm-rubric`, and `promptfoo eval -c promptfooconfig.yaml` runs it. Its documented GitHub Action, `promptfoo/promptfoo-action@v1`, runs a before-and-after comparison on pull requests that modify prompts and posts the result as a comment, with caching of model outputs. It covers the smoke-suite-plus-comment part of this chapter with less code. The per-slice baseline gate is logic you would still need to express or add yourself. I did not run promptfoo for this book.

## Common mistakes

- **Gating on one average.** A broken slice hides behind healthy ones. Gate per slice.
- **Only an absolute threshold.** A system far above the bar can lose ten points unnoticed. Compare with a stored baseline as well.
- **Storing only aggregate scores.** Without per-case results you cannot say which cases regressed.
- **Tolerating flakiness.** A gate that fails at random gets re-run until green, then ignored. Measure the noise and remove it.
- **A cache key that leaves something out.** If the model version, sampling settings or tool definitions are not in the key, the cache serves stale outputs.
- **Prompts outside version control.** A prompt edited in a dashboard triggers nothing and leaves no diff.
- **Re-recording the baseline to make a failure go away** without a recorded decision.
- **One test per case in pytest.** Any unstable case then breaks the build. Assert on slices.
- **Never pruning or refreshing the suite.** It grows slow, saturated, and tuned to itself.

## Summary

A regression suite is a fixed, versioned set of cases run automatically on every change, with a stored baseline and a gate. Build it from fixed bugs, critical paths and one or more cases per failure mode, and tag cases by slice. Run a small smoke suite on every pull request and the full suite nightly. Gate with absolute floors, a no-regression rule against the baseline, and both applied per slice. Keep the gate trustworthy with tolerances, repeated trials and a cache keyed by everything that determines the output. Report a case-level diff on the pull request. Treat prompts, model versions and tool definitions as versioned inputs that trigger the suite, and give the suite an owner who adds, retires and refreshes cases.

## Terms introduced

- **regression suite**: a fixed, versioned set of test cases with scorers and pass rules, run on every change to detect behaviour that got worse.
- **CI (continuous integration)**: automation that runs checks on every proposed change before it is merged.
- **release gate**: an automated check that blocks a change from merging or deploying unless its eval results satisfy stated rules.
- **threshold**: a value a metric must reach for a gate to pass; absolute when it is a fixed number, relative when it is defined against a baseline.
- **per-slice gate**: a gate rule applied separately to each named subset of the cases, so that an average cannot hide a broken subset.
- **tolerance band**: the amount by which a metric may fall below its baseline before the gate fails, set a little wider than the measurement's noise.
- **flaky eval**: an eval whose result changes between runs when the system has not changed.
- **smoke eval**: a small, fast subset of the suite run on every change to catch obvious breakage.
- **full eval**: the complete suite, run on a schedule or before a release.
- **output cache (snapshot)**: stored model or tool outputs keyed by everything that determines them, replayed in later runs to remove noise and cost.
- **saturated case**: a case that every recent version passes, so that it no longer distinguishes good changes from bad ones.

## Interview questions

**1. How would you add evals to a CI pipeline for an LLM feature?**
I would keep a versioned regression suite in the repository with a stored baseline of per-case results. On every pull request that touches a prompt, model configuration, tool definition or the eval data, CI runs a smoke subset in a few minutes and a gate script compares it with the baseline per slice and exits non-zero on failure. It posts a comment listing regressed and fixed cases. The full suite runs nightly and before releases. Model outputs are cached by a hash of model, prompt and input so that unchanged cases are free and stable.

**2. What is the difference between an absolute threshold and a no-regression rule, and why use both?**
An absolute threshold says the metric must be at least a fixed value; it sets a minimum standard but lets a strong system lose a lot before failing. A no-regression rule says the metric must not fall more than a tolerance below the stored baseline; it catches drops immediately but permits slow decay across many small changes. Together, the floor stops decay and the baseline comparison catches sudden drops.

**3. Your overall eval score dropped from 0.97 to 0.88 and the gate, set at 0.85, passed. What was wrong with the gate?**
It checked only an average against a fixed bar. The drop was probably concentrated in one slice, where the damage could be total while the average stayed above the bar. I would add per-slice checks and a comparison with the baseline, so that a slice falling from 1.00 to 0.50 fails regardless of the average.

**4. The eval check on pull requests fails about one run in five with no relevant change. What do you do?**
First measure it: run the suite several times on the same commit and find which cases flip. Then remove the noise at its source. Cache model outputs so unchanged inputs replay. For cases that truly vary, use repeated trials and gate on a pass rate, or widen the tolerance to at least one case for small slices. Pin model and judge versions. An unstable case is also a finding about the product, so I would look at why the model wavers there.

**5. What goes into the cache key for model outputs, and what can go wrong?**
Everything that determines the output: the exact model version, the system prompt, the user input, sampling settings, and tool definitions for agents. If something is missing, the cache returns outputs from an older configuration and the eval reports stale results. If the model is addressed by a moving alias, the key cannot see a provider-side change. A cached output is also a single sample, so it hides variation; I would still run repeated uncached trials nightly.

**6. How do you choose which cases go into the smoke suite?**
Every critical path, the fixed-bug cases with the highest cost, and at least one case for each failure mode and each slice, kept small enough to run in a few minutes. It is a deliberate subset of the full suite and not a random sample. When the nightly suite catches something the smoke suite missed, I add a case for it.

**7. Over six months, your suite's pass rate has risen to 99% but user complaints have not fallen. What might be happening?**
The suite may be saturated or the system tuned to it: the cases are ones the team has seen for months and prompts have been adjusted until they pass, while real traffic has moved on. I would check a held-out set and a fresh sample of production traffic, refresh the suite with recent failures, retire cases that no longer discriminate, and check that the scorers measure what users care about.

**8. The gate fails on a pull request the product manager wants shipped today. What are the acceptable ways forward?**
Read the regressed cases first. If the regression is real, fix it and re-run. If an expectation is out of date, update the case in the same pull request so the reviewer sees it. If the team accepts the trade-off, a named owner approves it, the reason is recorded, and the baseline is re-recorded in version control. Re-running until green or lowering the threshold for this one change are not acceptable, because they destroy the gate's meaning for every later change.

## Exercises

Solutions are in `code/ch12/solutions/`.

1. **A bug becomes a case.** A customer whose phone got wet in the rain was told the damage is covered. Write the regression case (id, input, expectation, tags) and run it against both prompts. What else must you update after appending it to the suite files, and why? (Solution: `ex1_new_case.py`.)
2. **Repeated trials.** Wrap the Helpline model so that a seeded fraction of answers comes back hedged and unhelpful. Run each warranty smoke case five times, classify every case as stable pass, stable fail or flaky, and apply a 4-of-5 rule. (Solution: `ex2_trials.py`.)
3. **A budget gate.** Using the run metadata, write a script that fails when a suite's token cost or wall-clock time exceeds a budget. Measure with an empty cache. (Solution: `ex3_budget.py`.)
4. **Fix the Friday change.** Create `prompts/v3.txt` that keeps the warm tone of `v2` and passes the gate, and run `python3 -m ch12.gate smoke --prompt v3`. Check that `friendly` is still 1.00. (No solution file: the one-line answer is to restore the "State exact durations..." sentence from `v1`.)
