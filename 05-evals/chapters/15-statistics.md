# Chapter 15: Statistics for evals: when a difference is real

## What you will learn

- Why a pass rate from 50 or 150 cases is an estimate with an error, and how to put a number on that error.
- How to compute a confidence interval for a pass rate by formula, and for any metric with the bootstrap.
- Why comparing two systems on the same cases is far more sensitive than comparing two averages, and how to do it.
- What a p-value and "statistically significant" mean, and what they do not.
- How many cases you need to detect a given difference, and what to do when you do not have them.
- How model randomness, judge errors, clustered cases and trying many variants each distort a result, and how to report honestly anyway.

## A pass rate is an estimate

You run an eval on 50 test cases and 40 pass. The pass rate (the share of cases that pass) is 80%. It is tempting to read that as a fact about your system. It is a fact about those 50 cases.

What you want to know is how the system does on all the inputs it will ever meet. Call that the true pass rate. You cannot measure it, because you cannot run every possible input. Your eval set is a sample from that large pool, and a different sample of 50 would have given a different number. The **sample size**, written *n*, is the number of cases in the sample.

You can see the effect by simulation. `code/ch15/intervals.py` invents a system whose true pass rate is exactly 80% and measures it on ten different random 50-case sets:

```
1. A system whose true pass rate is 80%, measured on ten different 50-case sets:
   70%  80%  78%  80%  76%  84%  72%  76%  82%  72%
```

Nothing about the system changed between those ten numbers. Only the cases did. If one team had measured 72% and another 84%, they would be arguing about nothing. Everything in this chapter is a way of asking the same question about a result: is this more than what a different draw of cases would produce?

Three assumptions sit under all of it, and you should check them for your own set. The cases resemble the inputs you care about. They are independent of each other (a later section deals with the case where they are not). And you did not tune the system on these same cases until the number looked good (a later section deals with that too).

## Variance and standard error

**Variance** measures how spread out a set of numbers is: the average squared distance from their mean. Its square root, the standard deviation, is in the same units as the numbers and is easier to think about.

For a single case that passes with probability *p*, the outcome is 1 or 0, and its variance is *p*(1 − *p*). At *p* = 0.8 that is 0.16. Averaging *n* independent cases divides the variance by *n*. So the measured pass rate has a standard deviation of

    standard error = sqrt( p (1 − p) / n )

The **standard error** is the standard deviation of an estimate: the typical distance between the pass rate you measured and the true one. In code:

```python
def standard_error(p: float, n: int) -> float:
    """Typical distance between a pass rate measured on n cases and the true rate."""
    return math.sqrt(p * (1 - p) / n)
```

For *p* = 0.8 and *n* = 50 this gives 0.0566, or 5.7 points. The script checks the formula against brute force by measuring 10,000 random 50-case sets and taking the standard deviation of the results:

```
2. Over 10,000 such sets: standard deviation of the measured rate = 0.0568
   formula sqrt(p(1-p)/n) = 0.0566
```

Two things to take from the formula. The error depends on *n*, not on how large the pool of possible inputs is. And it shrinks with the square root of *n*: to halve the error you need four times the cases.

## Confidence intervals for a pass rate

A standard error is hard to explain to a product manager. An interval is easier. A **confidence interval** is a range around your estimate, built by a procedure that captures the true value a stated share of the time, usually 95%. The simplest version is the estimate plus or minus 1.96 standard errors, because for a bell-shaped distribution 95% of the values fall within 1.96 standard deviations of the centre. The half-width, 1.96 × standard error, is the margin of error.

```python
def normal_ci(passes: int, n: int, z: float = Z95) -> tuple[float, float]:
    """The textbook interval: estimate plus or minus z standard errors."""
    p = passes / n
    margin = z * standard_error(p, n)
    return p - margin, p + margin
```

Here is what you get at common sizes for a pass rate of 80%:

```
3. 95% margin of error for a measured pass rate of 80%
        n  std error   margin     normal interval     Wilson interval
       50      0.057    ±11.1      68.9% to 91.1%      67.0% to 88.8%
      100      0.040     ±7.8      72.2% to 87.8%      71.1% to 86.7%
      200      0.028     ±5.5      74.5% to 85.5%      73.9% to 85.0%
      500      0.018     ±3.5      76.5% to 83.5%      76.3% to 83.3%
     1000      0.013     ±2.5      77.5% to 82.5%      77.4% to 82.4%
     2000      0.009     ±1.8      78.2% to 81.8%      78.2% to 81.7%
```

Memorise the second and third rows. An eval of 100 cases at around 80% is good to about ±8 points, and 200 cases to about ±5.5. Most eval sets in practice are this size, which means most single pass rates you will see are uncertain by more than the improvements people claim from them. Margins are widest at 50% and narrower near 0% or 100% (Exercise 1).

The interval's meaning is easy to get slightly wrong. It does not say there is a 95% probability that the true rate lies in this particular range. It says the method is right 95% of the time across the many evals you will run. For day-to-day work, read it as "the data are compatible with anything in this range".

### Small counts and the Wilson interval

The normal interval breaks when *n* is small or the rate is near 0 or 1. If all 8 cases in a slice pass, the formula gives a standard error of zero and an interval of "100% to 100%", which claims certainty from eight cases. The Wilson interval fixes this. It comes from the same bell-curve reasoning solved more carefully, and it pulls the centre slightly towards 50%:

```python
def wilson_ci(passes: int, n: int, z: float = Z95) -> tuple[float, float]:
    """Wilson interval: behaves sensibly for small n and for rates near 0 or 1."""
    p = passes / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    margin = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return centre - margin, centre + margin
```

```
4. Small slices: where the normal interval breaks
    8/8   normal  100.0% to 100.0%    Wilson  67.6% to 100.0%
    7/8   normal   64.6% to 110.4%    Wilson  52.9% to  97.8%
   11/12  normal   76.0% to 107.3%    Wilson  64.6% to  98.5%
   18/20  normal   76.9% to 103.1%    Wilson  69.9% to  97.2%
    2/20  normal   -3.1% to  23.1%    Wilson   2.8% to  30.1%
```

Use Wilson by default. It is never worse than the normal interval and it never produces 110%. The table is also the honest answer about slices (the tagged subsets of your cases, Chapter 3): eight out of eight tells you the true rate is probably above two-thirds and nothing more. Report tiny slices as counts ("7 of 8"), never as percentages, and do not rank slices whose intervals overlap almost completely. A slice you need to make decisions about needs enough cases of its own.

## The bootstrap: an interval for any metric

The formulas above work for a pass rate. Many metrics have no such formula: the mean of a graded score, an F1 score, a 95th-percentile latency, the average of per-slice averages. The **bootstrap** handles all of them with one idea.

You would like to see how the metric varies across many eval sets drawn from the real world, but you have one set. So you treat that set as a stand-in for the world. Draw *n* cases from your own results at random *with replacement*, meaning a case can be drawn more than once and some will be left out. Compute the metric on that resample. Repeat ten thousand times. The spread of those ten thousand values approximates the spread you would see across real eval sets, and the middle 95% of them is a confidence interval.

```python
def bootstrap_ci(
    items: Sequence,
    metric: Callable[[Sequence], float] = mean,
    n_resamples: int = 10_000,
    level: float = 0.95,
    seed: int = 0,
) -> tuple[float, float]:
    """Confidence interval for any metric, by resampling the items with replacement."""
    rng = random.Random(seed)
    n = len(items)
    stats = sorted(metric([items[rng.randrange(n)] for _ in range(n)]) for _ in range(n_resamples))
    lo = stats[int((1 - level) / 2 * n_resamples)]
    hi = stats[int((1 + level) / 2 * n_resamples) - 1]
    return lo, hi
```

No model is called again. The bootstrap resamples scores you already have, so it costs milliseconds. `bootstrap_demo.py` applies it to a 150-case run of Kvartal, the earnings-call question-answering system, first to the pass rate, where the answer can be checked against Wilson, and then to a macro-average (the mean of the four slice pass rates), which has no simple formula:

```
Pass rate 123/150 = 82.0%
  bootstrap 95% interval: 75.3% to 88.0%
  Wilson 95% interval:    75.1% to 87.3%

Macro-average over 4 slices: 75.2%
  bootstrap 95% interval: 68.3% to 82.1%
```

The two methods agree to within a point on the pass rate. The seed is fixed so the output is reproducible; with a different seed the ends move in the first decimal place.

The bootstrap has limits. With fewer than about 30 cases the resamples are too alike to trust. It cannot know about inputs your set does not contain. And it must resample the unit that is independent, which matters for clustered data later in the chapter.

## Case: Kvartal's new prompt scores 85% against 82%

Kvartal answers questions over earnings calls and filings. The team has an eval set of 150 questions in four slices: plain figures, questions where the filing gives both a reported and an adjusted figure, questions about guidance (what the company expects next quarter), and questions that need a calculation. The current prompt scores 123 of 150, which is 82.0%. An engineer adds a sentence telling the model to prefer the reported figure when both appear. The new prompt scores 128 of 150, 85.3%. The engineer wants to ship.

The scripted system in `code/ch15/kvartal.py` reproduces this exactly, and `python -m ch15.kvartal_case` runs the whole analysis. The first step is the two intervals:

```
1. The headline
   prompt v1: 123/150 = 82.0%   95% CI 75.1% to 87.3%
   prompt v2: 128/150 = 85.3%   95% CI 78.8% to 90.1%
```

The intervals overlap almost entirely. That alone does not settle it, and the reason is the most useful idea in this chapter.

### Unpaired: two independent averages

One way to compare is to treat the two runs as two separate samples, as if each prompt had been tested on its own 150 cases. The variance of a difference between independent estimates is the sum of their variances, so the standard error of the difference is the square root of the sum of the two squared standard errors:

```python
def unpaired_diff_ci(pass_a: int, n_a: int, pass_b: int, n_b: int, z: float = Z95) -> tuple[float, float, float]:
    """Difference of two pass rates treated as independent samples: (diff, low, high)."""
    pa, pb = pass_a / n_a, pass_b / n_b
    se = math.sqrt(standard_error(pa, n_a) ** 2 + standard_error(pb, n_b) ** 2)
    return pb - pa, pb - pa - z * se, pb - pa + z * se
```

```
2. Treating the two runs as independent samples (unpaired)
   difference +3.3 points, 95% CI -5.0 to +11.7
```

The difference could be anything from five points worse to twelve points better. That is inconclusive.

### Paired: the same cases, compared one by one

But the two prompts did not run on different cases. They ran on the same 150. A **paired comparison** uses that: for each case, compare the two systems' scores on that case, and analyse the per-case differences.

Pairing helps because most of the variation in an eval comes from the cases. Some questions are easy and both prompts pass them. Some are hard and both fail. That shared difficulty says nothing about which prompt is better, and in an unpaired comparison it is pure noise. Subtracting case by case cancels it. Only the cases where the two systems disagree carry information.

The paired bootstrap is the ordinary bootstrap applied to the per-case differences:

```python
def paired_bootstrap(
    pairs: Sequence[tuple[float, float]], n_resamples: int = 10_000, level: float = 0.95, seed: int = 0
) -> tuple[float, float, float]:
    """Mean per-case difference (candidate minus baseline) with its interval: (diff, low, high)."""
    diffs = [b - a for a, b in pairs]
    lo, hi = bootstrap_ci(diffs, mean, n_resamples, level, seed)
    return mean(diffs), lo, hi
```

`paired_scores` builds the pairs from two `evalkit` runs by matching case ids. The result:

```
3. Using the fact that both ran on the same cases (paired)
   same result on 133 cases; 11 fixed, 6 regressed
   difference +3.3 points, 95% CI -2.0 to +8.7
   sign test on 11 vs 6: p = 0.33
```

The interval is now 10.7 points wide instead of 16.7. Same data, same difference, a third less uncertainty, and the only cost was keeping the case ids. With systems that agree on more cases the gain is larger still. Always pair when you can, which for offline evals is nearly always.

The interval still includes zero. The second line shows why. The net gain of five cases is made of 11 cases fixed and 6 regressed. The new prompt changed 17 answers, and not all for the better.

### A test on the flipped cases

There is a very direct way to reason about flips. If the two prompts were equally good, a case that flipped would be as likely to flip one way as the other, like a coin toss. So ask: if I tossed a fair coin 17 times, how often would I see a split at least as lopsided as 11 to 6?

```python
def flip_test(fixed: int, regressed: int) -> float:
    n, k = fixed + regressed, min(fixed, regressed)
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * tail)
```

This is the sign test, also known as the exact form of McNemar's test. It counts the ways of getting 6 or fewer heads in 17 tosses, divides by all 2¹⁷ outcomes, and doubles the result to cover lopsidedness in either direction. The answer is 0.33. A fair coin produces a split this uneven a third of the time.

## What a p-value means

That 0.33 is a **p-value**: the probability of seeing a result at least as extreme as yours if there were truly no difference between the systems. A small p-value means your data would be surprising if nothing had changed. A large one means your data are what no change would often produce.

**Statistical significance** is a convention laid on top: a result is called significant when its p-value is below a threshold chosen in advance, usually 0.05. It is equivalent to the 95% confidence interval on the difference excluding zero.

What a p-value does not mean:

- It is not the probability that the new prompt is no better. A p of 0.33 does not say there is a 33% chance the prompts are equal.
- A large p-value is not evidence of no difference. Kvartal's result is compatible with a real 3-point gain. The eval was too small to tell.
- A small p-value says nothing about size. With 50,000 cases a 0.3-point improvement can be highly significant and worth nothing.
- The 0.05 line has no special property. A p of 0.04 and a p of 0.06 are nearly the same evidence.

That third point is the difference between statistical and practical significance. Statistical significance asks whether a difference is distinguishable from noise. Practical significance asks whether it is large enough to matter given what the change costs. You need both, and the interval serves both: check that it excludes zero, then check whether its low end is still a difference you would care about. An interval of +0.2 to +0.9 points is real and probably not worth a 30% increase in prompt length.

## How many cases you need

The Kvartal team's next question is whether 150 cases could ever have answered this. **Power** is the probability that an eval detects a difference of a given size when that difference really exists. An eval with low power will usually come back inconclusive, and its occasional "significant" results will overstate the effect.

The sample size needed depends on four things: the size of the difference you want to detect, how noisy each case is, the significance threshold (0.05), and the power you want (80% is the usual target). For a paired comparison the noise is governed by the flip rate, the share of cases on which the two systems disagree:

```python
def sample_size_paired(delta: float, flip_rate: float, power: float = 0.80, alpha: float = 0.05) -> int:
    z_a, z_b = NormalDist().inv_cdf(1 - alpha / 2), NormalDist().inv_cdf(power)
    return math.ceil((z_a + z_b) ** 2 * (flip_rate - delta ** 2) / delta ** 2)
```

The two `z` values are 1.96 and 0.84, so their squared sum is about 7.85, and the formula is close to *n* ≈ 7.85 × flip rate / difference². The unpaired version, `sample_size_unpaired`, replaces the flip rate with the sum of the two systems' per-case variances. `python -m ch15.power` prints the table:

```
Cases needed for an 80% chance of detecting a difference (5% significance level)
Baseline pass rate 80%. Paired columns: both systems run on the same cases.

difference  unpaired, per system  paired, 10% flips  paired, 20% flips
       1 pt                24,638              7,842             15,690
       2 pt                 6,036              1,955              3,917
       3 pt                 2,626                865              1,737
       5 pt                   903                307                621
      10 pt                   197                 71                150

Check by simulation: 978 paired cases, 7.2% of cases fixed and 4.2% regressed (a true +3 points)
  sign test reaches p < 0.05 in 76% of 2,000 simulated experiments
  with 150 cases: 13%
```

Halving the difference you want to detect quadruples the cases. A 10-point difference shows up on a hundred cases. A 1-point difference needs thousands even when paired. The simulation at the bottom checks the formula: with the cases it prescribes, the exact sign test detects a true 3-point gain 76% of the time (slightly under the 80% target because the exact test is a little conservative), and with 150 cases only 13% of the time.

For Kvartal:

```
4. Could 150 cases have settled it?
   flip rate 11.3%; smallest difference 150 paired cases detect 80% of the time: 7.5 points
   cases needed to detect 3 points: 981 paired, 2400 per system unpaired
```

A 150-case set with this flip rate reliably detects differences of 7.5 points or more. To resolve 3 points the team would need about a thousand cases. The eval was never going to settle the question, whichever way the number had come out.

### What the team did instead

Writing 830 more cases is expensive, and an overall average was the wrong target anyway. The flips were not spread evenly:

```
5. Where the flips are
   fixed:     {'adjusted': 11}
   regressed: {'guidance': 6}
   guidance slice under v2: 14/20, 95% CI 48% to 85%
```

All 11 fixes are in the slice the prompt change targeted. All 6 regressions are in guidance questions, where the new instruction to prefer the reported figure made the model answer with last quarter's reported revenue instead of the forecast. Six of twenty is suggestive, and its interval (48% to 85%) is too wide to act on. A drop from 100% to 70% is a large effect, though, and large effects need few cases. The team wrote 100 more guidance questions in an afternoon and re-tested that slice:

```
6. Re-test on a larger guidance slice (20 original + 100 new cases)
   On 120 cases (1 trial per case), prompt v2 scored 70.0% (95% CI 61.3% to 77.5%) against 100.0% (96.9% to 100.0%) for prompt v1.
   Paired difference: -30.0 points (95% CI -38.3 to -21.7); 0 cases fixed, 36 regressed, sign test p < 0.001.
   The interval excludes zero.
```

The regression is real: 36 cases regressed and none were fixed. The prompt would have shipped a 30-point drop on guidance questions behind a 3-point rise in the average. The team added one sentence for guidance questions (prompt v3) and ran everything:

```
7. Prompt v3 (keeps the fix, adds a rule for guidance questions), all 250 cases
   On 250 cases (1 trial per case), prompt v3 scored 93.6% (95% CI 89.9% to 96.0%) against 89.2% (84.7% to 92.5%) for prompt v1.
   Paired difference: +4.4 points (95% CI +2.0 to +7.2); 11 cases fixed, 0 regressed, sign test p < 0.001.
   The interval excludes zero.
```

Eleven fixed, none regressed, and an interval that excludes zero. The 250-case set over-represents guidance questions, so 93.6% is not an estimate of production accuracy. The paired difference is the number the decision rests on, and v3 ships.

The general lesson: when the overall comparison is underpowered, look at where the flips are, grow the set in the slice where the effect is concentrated, and test there. Statistics told the team that 150 cases could not answer the question. Error analysis (Chapter 8) told them which 100 cases to write.

## Variance from the model itself

So far the only randomness was which cases you happened to have. Models add a second source. They are non-deterministic: the same prompt can produce different outputs on different calls. Run the same eval twice and the pass rate moves even though nothing changed.

The remedy is to run each case several times (trials) and look at both sources. `trials.py` switches on run-to-run variation in the scripted Kvartal model and runs the same prompt five times:

```
Same prompt, same cases, five trials:
  pass rate per trial: 86.7%  86.0%  85.3%  84.0%  82.7%
  cases: 108 always pass, 11 always fail, 31 pass in some trials only

  between-case variance 0.0780   within-case (trial-to-trial) variance 0.0500
  run-to-run noise of a single trial's pass rate: ±3.6 points
  standard error of the pass rate with 1 trial(s) per case: 2.9 points
  standard error of the pass rate with 5 trial(s) per case: 2.4 points

  Report: 84.9% ± 4.8 points (95% CI), 150 cases x 5 trials
```

Identical runs range from 82.7% to 86.7%. That four-point spread is larger than the difference the team was trying to detect in the case above. If you compare one run of prompt A with one run of prompt B on a live model, part of what you see is this.

The total variance splits into two parts. *Between-case variance* is how much cases differ from each other in their average pass rate. *Within-case variance* is how much a single case varies from trial to trial. With *n* cases and *k* trials per case, the variance of the overall pass rate is

    between / n  +  within / (n × k)

```python
def variance_components(per_case: list[list[float]]) -> tuple[float, float]:
    """(between-case variance, within-case variance) from a cases x trials table of scores."""
    k = len(per_case[0])
    within = mean(pvariance(row) * k / (k - 1) for row in per_case)   # trial-to-trial, per case
    between = max(0.0, pvariance([mean(row) for row in per_case]) - within / k)  # case-to-case
    return between, within
```

More trials shrink only the second term. Going from one trial to five cut the standard error from 2.9 to 2.4 points, and fifty trials would not get it below 2.3, because the case-to-case part remains. More cases shrink both terms. If you can afford 750 model calls, 750 cases once is better than 150 cases five times (Exercise 4). Trials still earn their place: they tell you which cases are unstable (31 here), which is a finding in itself, and three to five trials cheaply remove most of the run-to-run noise.

In practice: average each case over its trials first, then treat the per-case averages as your data. Intervals, the bootstrap and paired comparisons all work on those averages unchanged. Report the number of trials next to the number of cases.

## Trying twenty variants and picking the best

An engineer tries twenty prompt variants on one development set and reports the best. `winners.py` simulates exactly this. Each variant's true quality is within two points of the baseline, the dev set has 400 cases, and the winner is then re-tested on 2,000 fresh held-out cases:

```
One search: baseline 80.0% on a 400-case dev set; twenty variants scored
  76 78 78 78 78 79 79 79 80 80 80 81 82 82 82 82 82 83 83 85
  winner on dev:        +5.0 points over the baseline
  winner on held-out:   +0.9 points (2000 fresh cases)
  winner's true gain:   +1.3 points (known only because this is a simulation)

Average over 2,000 such searches:
  winner's gain on dev:      +4.1 points
  winner's gain on held-out: +1.0 points
  winner's true gain:        +1.0 points

If all twenty variants were exactly as good as the baseline, the best would still
look +3.7 points better on average, and at least 3 points better 61% of the time.
```

The best variant looks five points better on the dev set and one point better on fresh cases. (The single search uses a seed chosen to sit near the average, which is printed beneath it.) The winner is not a fraud; it really is about a point better. But four of its five points were luck. Each variant's dev score is its true quality plus noise, and choosing the maximum selects for high noise as much as for high quality. The last two lines are the stark version: twenty variants that are all identical to the baseline still produce a "3-point winner" most of the time.

This is the **multiple comparisons** problem: the more things you try on the same data, the more likely it is that one of them looks good by chance. It applies to prompt variants, models, hyperparameters, and to checking many slices for "the one that improved".

The cure is a held-out confirmation. Keep a second set of cases (the held-out set of Chapter 4) that plays no part in the search. Search on the dev set as freely as you like, pick one winner, and run that one winner once on the held-out set. That single comparison is not inflated, because the held-out cases had no part in choosing it. Report the held-out number. A rougher alternative when you have no second set is to demand stronger evidence: with twenty comparisons, require p below 0.05 / 20 = 0.0025 for each (the Bonferroni correction, Exercise 3). The held-out set also wears out. Every time you look at it and go back to change the system, it becomes a little more like a dev set, so refresh it periodically.

## Judge noise is measurement error

When the scorer is an LLM-as-judge (a model that grades outputs, Chapter 6), the scores themselves contain errors. Suppose that, measured against human labels, your judge passes 90% of answers that are really good and 15% of answers that are really bad. `judge_noise.py` simulates a system whose true pass rate is 80%, on 200 cases:

```
True pass rate 80%, 200 cases, 5,000 simulated evals

measurement                                 average  95% margin
human labels (no judge error)                 79.9%        ±5.6
judge verdicts, used as they are              75.0%        ±6.0
judge, corrected with exact error rates       79.9%        ±8.0
judge, corrected with rates from 100 labels    79.8%       ±12.1
```

Two effects appear. The first is bias: the judge reports 75%, not 80%, and no number of cases will fix that. If you know the judge's two error rates you can undo it:

```python
def corrected(observed: float, tpr: float, fpr: float) -> float:
    """Undo the judge's known error rates to estimate the true pass rate."""
    return (observed - fpr) / (tpr - fpr)
```

The second is that the correction widens the interval. Dividing by (0.90 − 0.15) stretches the margin from ±6.0 to ±8.0 points, and if the error rates themselves were estimated from only 100 human-labelled answers, their uncertainty carries through and the margin becomes ±12.1. A judge that is right most of the time still costs you roughly half your effective sample size or more.

Three practical consequences. When comparing two systems with the same judge, the bias largely cancels in the difference, provided the judge is not better at grading one system's style than the other's, so paired comparisons with a judge are more trustworthy than absolute pass rates from one. Judge errors still shrink the measured difference (here by the same factor of 0.75), so you need more cases to detect it. And the size of your human-labelled calibration set matters as much as the size of your eval set, because it bounds how well you know the judge.

## Clustered cases

Lexa, the legal assistant, is evaluated on 240 questions: 8 questions about each of 30 contracts. If one contract was scanned badly, all 8 of its questions are likely to fail together. Those are not 8 independent observations. They are closer to one observation recorded eight times.

Every formula so far assumed independent cases. Applied to clustered data, they give intervals that are too narrow. The fix is to resample the unit that is independent, which here is the contract. A cluster bootstrap draws 30 contracts with replacement and takes all the questions of each:

```python
def cluster_bootstrap_ci(
    clusters: Sequence[Sequence[float]], n_resamples: int = 10_000, level: float = 0.95, seed: int = 0
) -> tuple[float, float]:
    """Interval for a mean when cases come in groups: resample whole groups, not cases."""
    def pooled_mean(sample: Sequence[Sequence[float]]) -> float:
        return sum(sum(c) for c in sample) / sum(len(c) for c in sample)

    return bootstrap_ci(clusters, pooled_mean, n_resamples, level, seed)
```

`clustered.py` generates results in which a few contracts are hard for every question:

```
Lexa: 172/240 = 71.7% over 30 contracts x 8 questions
per-contract passes: 7 8 0 0 4 3 8 2 5 7 8 8 8 7 7 7 8 8 3 3 8 7 7 7 8 4 2 5 6 7

  treating 240 questions as independent: 65.7% to 77.0%
  bootstrap over questions:              65.8% to 77.1%
  bootstrap over contracts:              60.0% to 82.5%

  design effect 3.8: these 240 questions carry the information of about 64 independent ones
  standard error: 2.9 points naive, 5.6 points clustered
```

The honest interval is twice as wide. The 240 questions carry about as much information as 64 independent ones. Clusters hide in many eval sets: several questions per document, several turns per conversation, several synthetic variations of one seed example, several tasks in one repository. Tag each case with its cluster in the metadata and resample by it. When you grow such a set, more documents help far more than more questions per document.

## Reporting results honestly

A result is reported properly when a reader could tell whether to believe it. That takes five things: the number of cases, the interval on each rate, the paired difference with its interval, the flip counts, and the number of trials. `report_comparison` in `stats.py` produces all of it from two `evalkit` runs; it printed the paragraphs in steps 6 and 7 of the case. As a template sentence:

> On *N* cases (*K* trials per case), the candidate scored *X*% (95% CI *a* to *b*) against *Y*% (*c* to *d*) for the baseline. Paired difference: *D* points (95% CI *e* to *f*); *F* cases fixed, *R* regressed. The cases were [held out from / used during] development.

For the original Kvartal comparison this reads: on 150 cases with one trial each, prompt v2 scored 85.3% (78.8% to 90.1%) against 82.0% (75.1% to 87.3%); paired difference +3.3 points (−2.0 to +8.7); 11 fixed, 6 regressed, all regressions in guidance questions; cases used during development. Nobody reading that sentence would ship on it, which is what an honest report is for.

Say also what was done to get there: how many variants were tried, whether any cases were removed, whether the judge was calibrated. And never write that there is "no difference" when you mean the eval could not detect one. Write the interval.

### Reading other people's claims

The same checklist turns into questions for any eval result you are shown, in a paper, a vendor's deck or a colleague's pull request:

- How many cases? If the answer is under a few hundred and the claimed difference is a few points, the margin table already tells you it is within noise.
- Is there an interval, or only a point estimate?
- Were both systems run on the same cases, and is the difference analysed as paired?
- How many trials, and was the same number used for both systems?
- How many variants were tried before this one was picked, and was it confirmed on cases not used for picking?
- Are the cases independent, or many per document?
- Who or what did the scoring, and how was that scorer validated?
- Is the difference large enough to matter, even if real?

## Tool walkthrough: `scipy.stats` and `numpy`

Everything above runs on the standard library, so that you can read each calculation. In a real codebase you would lean on SciPy and NumPy, which are faster and have been checked by many more people. They are one option; `statsmodels` covers the same ground with more statistical tests built in (including McNemar's test and power calculations), and R is what statisticians use.

Unlike most tool walkthroughs in this book, this one was executed. `code/ch15/scipy_check.py` was run in a virtual environment with SciPy 1.17.1 and NumPy 2.4.6, installed from `code/ch15/requirements.txt`. Function names were checked against the SciPy 1.18.0 reference pages for `scipy.stats.bootstrap`, `scipy.stats.binomtest` and `BinomTestResult.proportion_ci`, and against the `scipy.stats` index (`https://docs.scipy.org/doc/scipy/reference/stats.html`), in November 2026.

An interval for a pass rate comes from `binomtest`, whose result has a `proportion_ci` method:

```python
from scipy import stats as st

theirs = st.binomtest(passes, n).proportion_ci(confidence_level=0.95, method="wilson")
exact = st.binomtest(passes, n).proportion_ci(confidence_level=0.95, method="exact")
```

The paired bootstrap is `scipy.stats.bootstrap` with `paired=True`, which resamples the same indices from both arrays:

```python
res = st.bootstrap((b, a), lambda x, y, axis: np.mean(x - y, axis=axis), paired=True, vectorized=True,
                   n_resamples=10_000, confidence_level=0.95, method="percentile",
                   rng=np.random.default_rng(15))
```

The sign test is a binomial test on the flipped cases against a probability of one half:

```python
st.binomtest(fixed, fixed + regressed, p=0.5).pvalue
```

Output of `python -m ch15.scipy_check`:

```
1. Interval for one pass rate (123/150)
   Wilson, ours:  0.7508 to 0.8732
   Wilson, SciPy: 0.7508 to 0.8732
   exact (Clopper-Pearson), SciPy: 0.7490 to 0.8779
   normal, ours:  0.7585 to 0.8815
   normal, SciPy: 0.7585 to 0.8815

2. Paired bootstrap of the difference
   ours:  +0.0333, 95% CI -0.0200 to +0.0867
   SciPy: +0.0333, 95% CI -0.0200 to +0.0867   (standard error 0.0273)

3. Sign test on the flipped cases
   ours:  p = 0.3323
   SciPy: p = 0.3323

4. Unpaired test of 123/150 against 128/150
   SciPy chi-square test, no continuity correction: p = 0.4349
   SciPy Fisher exact test: p = 0.5325

5. Sample size for 80% against 83%, unpaired
   ours:  2,626
   SciPy quantiles: 2,626
```

The hand-written functions and the library agree to four decimal places. A few notes on the mapping:

- `scipy.stats.bootstrap` defaults to `method="BCa"`, a refinement of the percentile method that corrects for skew. The call above passes `method="percentile"` to match the plain version in this chapter. BCa is a reasonable default in your own code.
- The `rng` argument is how you fix the seed. The reference page describes the older `random_state` keyword as legacy.
- The SciPy index lists no McNemar function. The `binomtest` call on the flips is the exact McNemar test.
- SciPy has no ready-made sample-size function for two proportions. Section 5 uses only its normal quantiles (`st.norm.ppf`).
- Section 4 shows what the unpaired tests say about the same data: p-values of 0.43 and 0.53, weaker evidence than the paired 0.33, as the intervals predicted.

What the library replaces is `stats.py`. What it does not replace is knowing which calculation to ask for: paired or not, resampling cases or clusters, one comparison or the best of twenty.

## Common mistakes

- **Reporting a pass rate with no *n* and no interval.** "82%" from 50 cases and "82%" from 5,000 are different claims.
- **Shipping on a difference smaller than the margin of error.** Check the table: at 150 cases, 3 points is well inside the noise.
- **Comparing two averages when the cases are the same.** Keep the case ids and compare per case. It is free precision.
- **Reading "not significant" as "no difference".** An underpowered eval cannot find anything. Report the interval and the size of difference the eval could have detected.
- **Reading "significant" as "important".** Look at the size of the difference and the low end of its interval.
- **Picking the best of many variants and reporting its dev-set score.** Confirm the winner once on held-out cases and report that.
- **Percentages on tiny slices.** "100% on the Spanish slice" from 6 cases is 6 of 6, with a Wilson interval starting near 61%.
- **One run per system on a non-deterministic model.** Two runs of the same system can differ by several points.
- **Treating many questions about one document as independent.** Resample by document.
- **Treating judge scores as ground truth.** A judge has error rates. Measure them and expect wider intervals.
- **Testing until it passes.** Re-running an eval until the number crosses the threshold is multiple comparisons with one variant.

## Summary

A pass rate is an estimate from a sample, and its uncertainty is set mainly by the number of cases: about ±8 points at 100 cases and ±5.5 at 200 for a rate near 80%. Use a Wilson interval for pass rates and the bootstrap for everything else. To compare two systems, run both on the same cases and analyse the per-case differences with a paired bootstrap and a count of fixed and regressed cases. This is much more sensitive than comparing two averages. A p-value tells you how surprising the data would be under no difference; it does not tell you the difference is large or that its absence is proven. Before running a comparison, check with a power calculation whether your set can detect the difference you care about, and if it cannot, grow the set where the effect is concentrated. Model randomness, judge error and clustered cases all widen the true interval, and picking the best of many variants inflates the winner's score until a held-out set corrects it. Report *n*, intervals, the paired difference, the flips and the trials every time.

## Terms introduced

- **sample size**: the number of independent cases (*n*) an estimate is based on.
- **variance**: a measure of how spread out values are, the average squared distance from their mean.
- **standard error**: the standard deviation of an estimate, the typical distance between the measured value and the true one.
- **confidence interval**: a range around an estimate produced by a method that captures the true value a stated share of the time, usually 95%.
- **bootstrap**: estimating the uncertainty of any metric by recomputing it on many resamples of your own results drawn with replacement.
- **paired comparison**: comparing two systems through their per-case differences on the same cases, which removes the variation due to case difficulty.
- **p-value**: the probability of a result at least as extreme as the one observed if there were truly no difference.
- **statistical significance**: the convention of calling a result real when its p-value is below a pre-chosen threshold, usually 0.05.
- **power**: the probability that an eval of a given size detects a difference of a given size when that difference exists.
- **multiple comparisons**: the inflation of chance findings that comes from trying many variants or slices on the same data and reporting the best.

## Interview questions

**1. Your eval has 100 cases and the pass rate went from 78% to 82% after a prompt change. Do you ship?**
Not on that alone. At 100 cases the margin of error on each rate is about ±8 points, so four points is well within noise. I would look at the paired result: how many cases were fixed and how many regressed, and whether the interval on the paired difference excludes zero. With a net change of four cases it almost certainly does not. I would then look at which cases flipped, since the regressions may point to a slice that got worse, and either grow the set where the effect is or decide on other grounds such as cost and risk.

**2. Why is a paired comparison more powerful than comparing two pass rates?**
Most of the variance in an eval comes from differences between cases: some are easy for every system and some hard for every system. When both systems run on the same cases, that shared difficulty cancels in the per-case differences, so only the cases where the systems disagree contribute noise. The standard error of the difference then depends on the flip rate, which is usually much smaller than the sum of the two systems' variances.

**3. Explain a p-value to a product manager.**
It answers one question: if the change had made no real difference, how often would we see a gap this big just from the luck of which test cases we have? A p-value of 0.33 means a third of the time, so the result is not convincing. It is not the probability that the change does nothing, and a small value says nothing about whether the improvement is big enough to matter.

**4. How many test cases do you need?**
It depends on the smallest difference worth detecting. For a single pass rate near 80%, 200 cases give about ±5.5 points and 1,000 give ±2.5. For comparing two systems on the same cases, the number is about 8 × flip rate / difference squared: with a 10% flip rate, around 300 cases for a 5-point difference and around 900 for 3 points. Halving the detectable difference quadruples the cases. I would also size important slices separately, since each slice has its own much smaller *n*.

**5. An engineer tried 30 prompt variants and reports that the best one improves the dev set by 4 points. What is your concern, and what do you ask for?**
Selection inflates the winner's score: each variant's score is true quality plus noise, and the maximum picks up positive noise. Even 30 identical variants would produce an apparent winner by a few points. I would ask for the winner to be run once on a held-out set that played no part in the search, analysed as a paired comparison against the baseline, and I would trust that number.

**6. Your model is non-deterministic. How does that change how you run and report evals?**
A single run confounds model randomness with real differences, so I run several trials per case, typically three to five, average per case and compute intervals on those per-case averages. I report cases and trials. I also look at which cases are unstable, because those are often the interesting ones. With a fixed budget I prefer more cases over many trials, since trials reduce only the within-case part of the variance.

**7. Your eval set has 20 questions for each of 25 documents. What is wrong with computing a standard confidence interval over the 500 questions?**
The questions within a document are correlated, since a document that is hard to parse fails many of its questions together, so the 500 are not independent and the interval is too narrow. The independent unit is the document. I would use a cluster bootstrap that resamples documents, and when growing the set I would add documents before adding questions per document.

**8. You use an LLM judge that agrees with humans 88% of the time. What does that do to your results?**
It makes the measured pass rate biased, because false passes and false fails do not cancel exactly, and it adds noise. If I measure the judge's true-positive and false-positive rates on a human-labelled sample I can correct the bias, but the corrected estimate has a wider interval, and the uncertainty in those two rates adds to it. Differences between two systems scored by the same judge are more trustworthy than absolute rates, provided the judge is not biased towards one system's style.

## Exercises

Solutions are in `code/ch15/solutions/`.

1. **Margins at other rates.** Print the margin-of-error table for pass rates of 50%, 80% and 95% at *n* = 50 to 1,000, and write a function that returns the number of cases needed for a margin of ±2 points. Explain why 95% needs fewer cases than 50%. (`ex1_margins.py`)
2. **Report v3 against v2.** Use `report_comparison` to compare Kvartal's prompt v3 with prompt v2 on all 250 cases, and say in one sentence what the result does and does not tell you about production accuracy. (`ex2_v3_vs_v2.py`)
3. **False winners.** Simulate 1,000 searches over twenty variants that are all exactly as good as the baseline, each on 400 paired cases. In what share of searches does at least one variant reach p < 0.05 on the sign test? What share at the Bonferroni threshold of 0.05 / 20? (`ex3_false_winners.py`)
4. **Trials or cases.** Using the variance components from `trials.py`, compute the standard error of the pass rate for 150 cases × 1 trial, 150 × 5, 150 × 20, 375 × 2 and 750 × 1. Which is the best use of 750 model calls? (`ex4_trials_or_cases.py`)
