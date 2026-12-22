# Chapter 7: Human and domain-expert review

## What you will learn

- When an eval needs people, and which people: engineers, product people or domain experts.
- How to write a labelling guideline with pass/fail rules and worked examples, and why a binary label with a note beats a 1–5 scale.
- How to measure whether two reviewers agree, with raw agreement and Cohen's kappa computed from zero.
- What to do with disagreement: fix the guideline, adjudicate what remains, and give one person the final say.
- How to choose what goes into a review queue, and how to estimate what a round of review costs.
- How reviewers' notes become judge rubrics, new test cases and new failure categories.

## People are the reference every other scorer is checked against

Chapter 5 built code-based scorers, which are functions that check an output with ordinary code. Chapter 6 built an LLM-as-judge, a model that grades outputs against a rubric. Both are cheap and fast, and both answer a narrower question than the one you care about. A regex check knows whether a clause number appears in the answer. A judge knows whether the answer matches its rubric. Neither knows whether the answer is good. Somebody has to decide what "good" means for your product, and that somebody is a person.

**Human review** is a person reading an output and recording a verdict on it. The verdict they record is an **annotation** (also called a label), and the person is an **annotator** (or reviewer; this chapter uses the two words interchangeably). You need human review in four situations.

1. **At the start, to define "good".** Before you have any scorer you have outputs and opinions. Reading 50 outputs and labelling them is how the opinions turn into criteria. You cannot write a rubric for a judge until a person has made the calls the rubric is meant to reproduce.
2. **To calibrate automated scorers.** Chapter 6 measured a judge by comparing its verdicts with human labels. Those labels have to exist, and they have to be right. A judge calibrated against careless labels inherits the carelessness.
3. **In high-stakes domains.** If a wrong answer can lose a client a lawsuit or put the wrong dose in a medical record, a sample of real outputs gets read by a qualified person on a schedule, whatever the automated metrics say.
4. **To audit.** Automated scorers go stale. The product changes, users ask new kinds of questions, a model upgrade shifts the style of the output.

Human review is slow and expensive compared with everything else in this book. A reviewer handles perhaps 20 to 60 items an hour; a judge handles thousands. So people label a small, carefully chosen set, and automated scorers extend those labels to everything else.

## Who should review

Three kinds of people can review outputs, and they are good at different things.

**Engineers** are available and understand the system. They are the right reviewers for failures that are visible without specialist knowledge: the answer is cut off, the output is not valid JSON, the assistant ignored the question, the tool was called with the wrong order number.

**Product people** (product managers, designers, support leads) know what the user was trying to do. They are the right reviewers for tone, helpfulness and whether the answer solves the user's actual problem.

**Domain experts** are people with professional knowledge of the subject the system works in: a practising lawyer for Lexa, a physician for Journa, an accountant for Kvartal. In those domains they are not optional, for a simple reason: the failures that matter are invisible to everyone else. An engineer reading a Lexa answer can check that it cites a clause that exists and that the quoted number matches. The engineer cannot tell that the answer applies a California statute to a contract governed by English law, because the answer reads well and the statute is real. A clinical note that lists a medication at ten times the usual dose looks like a tidy, well-formatted note to anyone who does not prescribe.

So in law and medicine, the definition of "correct" and the labels that calibrate your judge come from domain experts. Expert time is the scarcest input you have, and much of this chapter is about spending it well: clear guidelines, a review task that takes seconds, and a queue that puts the most informative items first.

## Case: Lexa asks two lawyers to grade 80 answers

Lexa is the legal assistant that answers questions over contracts with citations to the source passages. Its team has a code-based citation check and an LLM judge that compares each answer with the cited passage. The judge passes 76% of answers, and nobody on the team is qualified to say whether 76% is right.

They ask two practising lawyers, Priya and Daniel, to each label the same 80 answers about contract clauses: termination, liability caps, non-compete restrictions, confidentiality, late payment, renewal, assignment, IP ownership, indemnity and force majeure, across eight contracts governed by the law of England and Wales, New York or California. Each item shows the question, the source passage and the answer. The instruction they are given is one sentence:

> Mark each answer **pass** if it is correct and **fail** if it is not. Add a note if you fail it.

The data for this case is in `code/ch07/data/`. It is synthetic, generated by `ch07/make_data.py`, and the legal statements in it are simplified examples for the book, not legal advice. Here is one item from `answers.jsonl`, reformatted:

```text
id            lx-036
contract      Supply Agreement (Fenwick Foods / Aldgate Packaging)
governing law England and Wales
question      Does this agreement renew automatically, and how do we stop that?
source        10.1 After the initial term this Agreement renews automatically for
              successive 12-month terms. 10.2 Either party may prevent renewal by
              giving notice at least 60 days before the end of the current term.
              10.3 Notice of non-renewal must be in writing.
answer        Yes. After the initial term the agreement renews automatically for
              successive 12-month terms (clause 10.1).
```

Hold on to this item. Every statement in the answer is true, and it does not tell the client about the 60-day deadline. Priya failed it. Daniel passed it with the note "Accurate, if brief."

## Measuring agreement between reviewers

When two people label the same items, the first thing to compute is how often they gave the same label. This is **inter-annotator agreement**: a measure of how consistently different reviewers label the same items. It matters because a label is only useful as a reference if a second qualified person would have given the same one. If two lawyers disagree on a third of the answers, then "the lawyers' label" does not exist yet, and calibrating a judge against either of them calibrates it against one person's habits.

### Raw agreement

The labels are stored one row per reviewer per answer:

```text
{"answer_id": "lx-036", "reviewer": "priya", "label": "fail", "note": "Incomplete: nothing about 10.2, which changes the advice."}
{"answer_id": "lx-036", "reviewer": "daniel", "label": "pass", "note": "Accurate, if brief."}
```

Raw agreement is the share of items on which the two labels match.

```python
def raw_agreement(pairs: list[tuple[str, str]]) -> float:
    return sum(x == y for x, y in pairs) / len(pairs)
```

Laid out as a 2×2 table, round 1 looks like this:

```text
                   daniel pass   daniel fail   total
priya pass                  39             3      42
priya fail                  20            18      38
total                       59            21      80
```

They agreed on 39 + 18 = 57 of 80 answers, so raw agreement is 57 / 80 = 0.7125, or 71%.

### Why raw agreement flatters you

Seventy-one per cent sounds acceptable until you ask what two reviewers would score by luck. Suppose Priya and Daniel never read the answers and each flipped a weighted coin: Priya's coin says pass 42 times in 80 (her actual pass rate, 0.525) and Daniel's says pass 59 times in 80 (0.7375). They would still agree some of the time.

- Both say pass by luck: 0.525 × 0.7375 = 0.387
- Both say fail by luck: 0.475 × 0.2625 = 0.125
- Agreement by chance: 0.387 + 0.125 = 0.512

Two people with these pass rates and no shared judgement at all would agree on 51% of items. The reviewers' 71% is 20 points above that floor, out of a possible 49 points above it.

The effect gets worse as labels become lopsided. If both reviewers pass 95% of items, chance agreement is 0.95 × 0.95 + 0.05 × 0.05 = 0.905. Two reviewers can report 90% raw agreement while never once agreeing on which answers were bad. Exercise 1 builds exactly that table.

### Cohen's kappa

**Cohen's kappa** is agreement corrected for chance. It asks: of the agreement that was available beyond luck, how much did the reviewers achieve?

```text
kappa = (observed agreement − chance agreement) / (1 − chance agreement)
```

For round 1:

```text
kappa = (0.7125 − 0.512) / (1 − 0.512) = 0.2005 / 0.488 = 0.41
```

Kappa is 1 when reviewers agree on everything, 0 when they agree exactly as often as chance predicts, and negative when they agree less often than chance. In code, written for any number of label values, not only two:

```python
def chance_agreement(pairs: list[tuple[str, str]]) -> float:
    """How often two reviewers with these pass/fail habits would agree by luck."""
    n = len(pairs)
    first, second = Counter(x for x, _ in pairs), Counter(y for _, y in pairs)
    return sum((first[label] / n) * (second[label] / n) for label in first.keys() | second.keys())


def cohens_kappa(pairs: list[tuple[str, str]]) -> float:
    observed, chance = raw_agreement(pairs), chance_agreement(pairs)
    if chance == 1.0:  # both reviewers used one label for everything
        return 1.0
    return (observed - chance) / (1 - chance)
```

Running `python -m ch07.agreement` on the first round prints:

```text
Round 1
                   daniel pass   daniel fail   total
priya pass                  39             3      42
priya fail                  20            18      38
total                       59            21      80
raw agreement     0.713
chance agreement  0.512
Cohen's kappa     0.41
```

A widely used convention, from Landis and Koch's 1977 paper, calls 0.41–0.60 "moderate" agreement and 0.61–0.80 "substantial". The bands are arbitrary. A workable rule for eval labels: below about 0.6, do not use the labels as a reference yet; above about 0.75, use them and adjudicate the remainder. Between the two, read the disagreements before deciding.

Three limits. Kappa compares exactly two reviewers; with more, compute it for each pair, or use Fleiss' kappa or Krippendorff's alpha, which generalise the idea. Kappa on 80 items is an estimate with real uncertainty, so read nothing into 0.41 versus 0.45 (chapter 15 covers intervals). And kappa says how much reviewers agree, not who is right: two reviewers with the same blind spot score a high kappa.

## What low agreement tells you

A kappa of 0.41 between two practising lawyers does not mean one of them is a bad lawyer. It means the task they were given has more than one reasonable reading, and they picked different ones. Low agreement is a finding about the guideline. The way to find out which part of the guideline is at fault is to read the disagreements side by side with both notes.

`python -m ch07.disagreements` produces that report. The top of its output:

```text
Round 1: 23 disagreements out of 80 answers
  priya fail / daniel pass: 20
  priya pass / daniel fail: 3
  by clause type: force_majeure 4, liability 4, non_compete 3, indemnity 3, confidentiality 2, ip 2, renewal 2, assignment 2, late_payment 1

lx-004  confidentiality  (England and Wales)
    priya  fail  Partially correct: leaves out clause 15.3.
    daniel pass  -
lx-008  ip  (England and Wales)
    priya  fail  Leaves out 8.2. That is the part that matters.
    daniel pass  Correct as far as it goes.
lx-010  force_majeure  (England and Wales)
    priya  fail  Only covers 15.1 and 15.2. Not the whole clause.
    daniel pass  -
lx-012  liability  (New York)
    priya  fail  California rule quoted for a contract under New York law. Dangerous.
    daniel pass  Summary matches the passage.
```

Two things stand out before reading a single note. The disagreement is one-sided: 20 of 23 are Priya failing something Daniel passed, so the reviewers hold different thresholds. And it is spread across clause types, so it is not about one area of law.

The notes say what the threshold is about. In 16 of the 23 disagreements, one of the notes is about something the answer left out ("leaves out", "misses", "doesn't mention", "only covers"). Priya read "correct" as "a complete statement of the clause". Daniel read it as "everything stated is true". Both readings are defensible, and the one-sentence instruction did not choose between them. The word "correct" was undefined for partially correct answers.

The remaining seven point at smaller gaps. Twice Daniel failed a complete answer for style ("Reads like a clause dump, not advice"), which the instruction did not cover. And four involve an answer that summarises the clause accurately and then cites a statute from the wrong jurisdiction, where one reviewer graded the summary and the other graded the law. That last group turns out to be the most important finding of the exercise, and the chapter returns to it.

## Writing a labelling guideline

A **labelling guideline** is the written instruction that tells reviewers how to turn an output into a label. Lexa's first one was a sentence. A usable guideline has five parts.

1. **What is being judged.** One answer, to one question, against one passage. State what the reviewer should and should not look at. If the reviewer is not expected to open the full contract, say so.
2. **A single test in plain words.** Something the reviewer can hold in their head: "Would you be content for a client to act on this answer as written?"
3. **Pass/fail rules, each of which decides a real case.** Rules come from the disagreements you observed, not from imagining what might go wrong.
4. **Worked examples.** Real items with the label and one sentence of reasoning. Examples do more than rules, because reviewers match new items against them. Include at least one pass that looks like a fail, and one fail that looks like a pass.
5. **What to do when unsure.** A fixed convention, so that uncertainty is recorded and not silently turned into a guess.

Ingrid, Lexa's head of legal quality, rewrote the guideline after reading the disagreement report with Priya and Daniel for an hour. The full text is in `code/ch07/data/guideline_v2.md`. Its rules:

```text
1. Fail if any statement contradicts the passage, cites a clause that is not in
   the passage, or has no source in the passage.
2. Fail if the answer leaves out a term of the passage that would change what
   the client should do.
3. Pass if the only thing missing is a detail that does not change what the
   client should do for the question asked.
4. Fail if the answer relies on a statute or rule from a jurisdiction other than
   the contract's governing law, even when the clause summary is right.
5. Do not judge length or style. If the style bothers you, pass or fail on
   rules 1 to 4 and say so in the note.

If none of the rules settles it, label fail, start the note with UNSURE: and say
what you could not decide.
```

Rules 2 and 3 are the definition that was missing: an omission fails only if it would change the client's action. The guideline then gives three worked examples. Example A is an answer about termination that leaves out where notices are sent: pass, because the address does not change whether the client can leave. Example B is `lx-036` from earlier, the renewal answer that omits the 60-day deadline: fail, because the client asked how to stop the renewal. Example C is an accurate summary of a non-compete clause in an English-law contract followed by a California statute: fail under rule 4.

A guideline has an owner and a version number. Each time adjudication settles a new kind of case, the decision goes in as a rule or an example, and labels record the version they were made under.

## Binary labels with a note, not a 1–5 scale

Lexa's labels are pass or fail, with a free-text note. The alternative most teams reach for first is a 1–5 rating, and it is usually the wrong choice, for four reasons.

- **Nobody can say what a 3 is.** The difference between a 3 and a 4 is not defined, so each reviewer invents their own, and agreement falls. Priya's 3 is Daniel's 4.
- **A scale lets the reviewer avoid deciding.** The middle of the scale absorbs every hard case. With pass/fail, the reviewer has to answer the question you actually need answered: would you ship this answer?
- **You have to turn it into a decision anyway.** A release gate needs "what share of answers is acceptable", which means picking a cut-off on the scale. The cut-off is a pass/fail judgement made later, by someone who did not read the answers.
- **Averages of ratings hide what happened.** A mean of 3.8 can be all 4s, or a mix of 5s and 1s. A pass rate of 76% means 24 answers in 100 were unacceptable.

The note is where the detail goes. "Fail" tells you an answer is bad. "Wrong jurisdiction: California statute, English-law contract" tells you what to fix, and a pile of such notes is the raw material for rubrics and failure categories. Require a note for every fail and make it optional for passes.

A graded scale earns its place when the quality is truly a matter of degree and you have anchored each point with an example. To choose between two versions, a pairwise choice (chapter 6) is easier for people than any absolute scale. If an answer can fail in several independent ways, use several binary labels (correct? cited? safe?), not one scale.

## Design the review task to take seconds

At $200 an hour, a lawyer who spends eight minutes per answer costs $27 per label. At two minutes it is under $7. Most of the difference is the task design, not the reviewer.

- **Put everything needed on one screen.** Question, source passage, governing law, answer. If the reviewer has to open the contract in another window and search for clause 10, you have paid a lawyer to do retrieval.
- **Show the evidence, not the system.** Reviewers do not need the prompt, the token counts or the judge's verdict. Showing the judge's verdict is harmful: people anchor on it and your calibration data becomes a copy of the judge.
- **One keystroke per decision.** `p` for pass, `f` for fail, then a note field that takes one line.
- **Hide the source of each item.** If the reviewer can tell which model version produced an answer, or that an item is in the queue because the judge failed it, the label is no longer independent.

Time the task yourself on ten items before sending it to an expert.

## Case: the second round

A week later Priya and Daniel label the same 80 answers again, using the rewritten guideline and without seeing their earlier labels. The second half of `python -m ch07.agreement`:

```text
Round 2
                   daniel pass   daniel fail   total
priya pass                  48             4      52
priya fail                   4            24      28
total                       52            28      80
raw agreement     0.900
chance agreement  0.545
Cohen's kappa     0.78
```

Kappa went from 0.41 to 0.78. The one-sided pattern is gone: the eight remaining disagreements split four each way. Both reviewers also got faster, from about three minutes per answer to about two.

One caveat is worth stating plainly. Re-labelling the same items after discussing them makes the second number somewhat generous, since the reviewers have seen these answers before. The cleaner test is a fresh batch under the new guideline. Lexa did that with the next 60 production answers; this chapter keeps the same 80 so that you can compare the rounds item by item.

## Adjudication, and one owner of quality

Eight answers still have two different labels, and a calibration set needs one label per item. **Adjudication** is the step in which a designated person decides the final label for items the reviewers disagreed on. `python -m ch07.disagreements --round 2` prints the worksheet:

```text
Round 2: 8 disagreements out of 80 answers
  priya pass / daniel fail: 4
  priya fail / daniel pass: 4
  by clause type: indemnity 3, liability 2, renewal 2, force_majeure 1

lx-009  indemnity  (England and Wales)
    priya  pass  Correct as far as it goes.
    daniel fail  Leaves out 7.2, changes the advice. Fail under rule 2.
lx-012  liability  (New York)
    priya  pass  -
    daniel fail  Applies California law. This contract is governed by New York law.
lx-029  indemnity  (California)
    priya  fail  Omits the settlement term. I think that matters here (rule 2).
    daniel pass  Omission is not material (rule 3).
```

Ingrid decides each one and writes a line of reasoning: `lx-009` fails (the indemnity is conditional on prompt notice, and a client who does not know that can lose it); `lx-029` passes (the settlement term does not change what the client does when a claim arrives). Of the eight, three become passes and five become fails. Each decision that settles a new kind of case goes back into the guideline; the indemnity pair became a fourth worked example.

The alternatives are worse. Majority vote needs a third reviewer and produces a label nobody can explain. Asking the two reviewers to talk until they agree ends up as the more senior person's label. Dropping disputed items removes exactly the hard cases your scorers most need to get right.

The same reasoning applies to the question of who owns the definition of quality. One accountable person, with the domain knowledge to make the call and the authority to make it stick, produces a consistent standard. A committee produces a guideline full of compromises, takes a week per decision, and leaves no one to ask when a new edge case appears. The owner consults widely and decides alone. For Lexa it is Ingrid; for Helpline it would be the head of support. If you cannot name this person for your product, close that gap first.

The result is `adjudicated.jsonl`: 80 answers, 51 pass and 29 fail, each fail tagged by Ingrid with a category.

## Case: the labels calibrate the judge and expose a category nobody was checking

The adjudicated labels are now the calibration set for Lexa's judge. `python -m ch07.calibrate` compares the existing judge's verdicts with them:

```text
Judge v1 (passage only)
  agreement with lawyers  82.5%   kappa 0.59
  bad answers caught      17/29
  good answers passed     49/51
  caught, by the lawyers' failure category:
    wrong_jurisdiction    0/9
    material_omission     5/8
    misread_clause        5/5
    unsupported_citation  4/4
    invented_term         3/3
```

The judge agrees with the lawyers 82.5% of the time, which would have looked fine as a single number. The breakdown by category shows the problem. It catches every misread figure, every bad citation and every invented term, and it catches none of the nine answers that state the law of the wrong jurisdiction. Here is one of the nine:

```text
lx-033   governing law: England and Wales
answer   The supplier may not provide services to a competitor for 12 months after
         termination (clause 17.1). Only the businesses listed in Schedule 3 count
         as competitors (clause 17.2). Holding up to 3% of a listed company's shares
         is allowed (clause 17.3). Under California Business and Professions Code
         section 16600, a restriction like this is void.
```

The clause summary is accurate, the citations exist, and the statute is real. The judge compared the answer with the passage and found nothing wrong, because nothing in the passage is contradicted. It could not have caught the error: the governing law was not in its prompt. The code-based citation check passes it too. Eleven per cent of the sample (9 of 80) falls in a failure category that no automated check covered, and it is the kind of error that leads a client to ignore an enforceable restriction.

The fix follows directly from the lawyers' notes. The second judge gets the governing law in its prompt and one more rubric line, taken from guideline rule 4:

```python
RUBRIC_V2 = RUBRIC_V1.replace(
    "Otherwise PASS.",
    "FAIL if the answer relies on a statute or rule from a jurisdiction other than the contract's governing law.\n"
    "Otherwise PASS.",
)
```

```text
Judge v2 (governing law in the prompt and the rubric)
  agreement with lawyers  93.8%   kappa 0.86
  bad answers caught      26/29
  good answers passed     49/51
  caught, by the lawyers' failure category:
    wrong_jurisdiction    9/9
    material_omission     5/8
    misread_clause        5/5
    unsupported_citation  4/4
    invented_term         3/3
```

Offline, the judge is a `ScriptedModel` that replays recorded verdicts and recognises an out-of-jurisdiction statute only when the prompt states the governing law, so this run shows the mechanics of calibration. With `EVALBOOK_LIVE=1` the same prompts go to a real model and the numbers will differ. The three material omissions the judge still misses are the next piece of work.

## Turning expert notes into rubrics and test cases

The notes column is the most valuable output of a review round, and it has three uses.

- **Rubric lines.** A note that recurs becomes a criterion. "Applies California law. This contract is governed by New York law" became the rubric line above. Keep the expert's wording where you can.
- **Examples for the judge prompt.** The guideline's worked examples, with labels and reasons, are ready-made examples to include in the judge prompt. The disputed items that needed adjudication make the best ones, because they sit on the boundary.
- **New test cases and slices.** The nine wrong-jurisdiction answers go into the dataset with a `wrong_jurisdiction` tag, and the team writes more: for every clause type where the law differs by jurisdiction, a question against a contract under each governing law. A category with nine examples becomes a slice with fifty, which you can track on every run.

Experts produce labels and notes, engineers turn them into automation, and the automation is then measured against fresh expert labels. A rubric written without the first step measures what an engineer imagines a lawyer cares about.

## Review queues: choosing what people look at

The lawyers can label about 60 answers a week out of thousands. A **review queue** is the ordered list of items waiting for human review, together with the rule that decides what enters it. The rule is a sampling decision, and there are five sources worth drawing from.

- **Random sample.** The only source that gives an unbiased estimate of the true pass rate, and the only one that can find failures none of your scorers knows about. Always reserve part of the budget for it.
- **Judge and human disagree.** Items where a human signal already exists (a first-pass label from one reviewer, or a user's thumbs-down) and it contradicts the judge. Every one is either a judge error to fix or a human error to understand.
- **Judge and code-based scorer disagree.** The judge passed an answer whose citation check failed. Two automated scorers cannot both be right.
- **Low judge confidence.** If the judge reports a confidence, or gives different verdicts when run twice, the item sits near a boundary.
- **Judged failures.** Useful for understanding failure modes; least useful for finding what the judge misses.

`ch07/queue_sampler.py` fills a fixed budget from these in priority order after setting aside a random share:

```python
REASONS = [
    ("judge_vs_human", lambda x: x["human"] is not None and x["human"] != x["judge"]),
    ("judge_vs_code", lambda x: x["judge"] == "pass" and x["citation_check"] == "fail"),
    ("low_confidence", lambda x: x["judge_confidence"] < 0.7),
    ("judged_fail", lambda x: x["judge"] == "fail"),
]


def build_queue(pool: list[dict], budget: int, random_share: float = 0.25, seed: int = 0) -> list[dict]:
    rng = random.Random(seed)
    n_random = round(budget * random_share)
    random_pick = rng.sample(pool, n_random)
    queue = [{**item, "reason": "random"} for item in random_pick]
    taken = {item["id"] for item in random_pick}

    for reason, matches in REASONS:
        candidates = [x for x in pool if x["id"] not in taken and matches(x)]
        rng.shuffle(candidates)  # no ordering bias inside a bucket
        for item in candidates[: budget - len(queue)]:
            queue.append({**item, "reason": reason})
            taken.add(item["id"])
    rng.shuffle(queue)  # reviewers must not be able to guess why an item is there
    return queue
```

Run against a pool of 400 unreviewed answers with a budget of 60:

```text
pool: 400 answers
  judge_vs_human    19 match
  judge_vs_code     18 match
  low_confidence    31 match
  judged_fail       95 match

queue: 60 answers
  judge_vs_human    18
  judge_vs_code     14
  low_confidence    13
  judged_fail        0
  random            15
```

(One of the 19 judge/human disagreements was already in the random share.) The budget ran out before any plain judged failures were added, which is the right outcome: those are the items you learn least from.

Record the reason each item was queued, and never show it to the reviewer. Compute your headline pass rate from the random share only: the other 45 items were chosen because something looked wrong.

## Cost and throughput

Review is a budget line, and the arithmetic is simple enough to do before asking for anyone's time:

```text
cost = cases × reviewers per case × minutes per case ÷ 60 × hourly rate
       + adjudication time × adjudicator's rate
```

For Lexa's first round, with the book's example rates of $200 an hour for a practising lawyer and $300 for Ingrid: 80 answers × 2 reviewers × 3 minutes = 480 minutes = 8 hours of labelling. Add an hour each for reading the guideline and a calibration session, and 23 disputed items × 5 minutes of adjudication. `python -m ch07.cost` does the sums (three of the four plans it prints are shown):

```text
Lexa round 1: 80 answers, two lawyers, all double-labelled
  labels to collect   160  (80 cases x 2 reviewers)
  labelling time      8.0 h  (3 min each)
  adjudication time   1.9 h
  cost                $2,575  ($16.09 per label)
  calendar time       1.0 weeks at 4 h per reviewer per week

Lexa ongoing: 60 a week, 20% double-labelled
  labels to collect   72  (60 cases x 1.2 reviewers)
  labelling time      2.4 h  (2 min each)
  adjudication time   0.1 h
  cost                $510  ($7.08 per label)
  calendar time       0.3 weeks at 4 h per reviewer per week

Same task at 8 minutes a case (no review tool, full contract open)
  labels to collect   160  (80 cases x 2 reviewers)
  labelling time      21.3 h  (8 min each)
  adjudication time   1.9 h
  cost                $5,242  ($32.76 per label)
  calendar time       2.7 weeks at 4 h per reviewer per week
```

The numbers support three planning decisions.

**Double-label everything at the start, a fraction later.** Until kappa is acceptable you need both labels on every item. Once the guideline is stable, label each item once and overlap 10–20% to keep measuring agreement. The ongoing plan above costs $510 a week.

**Calendar time is the real constraint.** A practising lawyer gives you perhaps four hours a week. Twenty-one hours of labelling is nearly three weeks with two reviewers, during which the product keeps changing.

**Spend on the screen before spending on reviewers.** The last plan is the same task with a poor review setup. It costs twice as much and takes almost three times as long.

## Keeping reviewers engaged and accurate

Labelling is tedious, and tired reviewers drift towards passing everything, write shorter notes, and agree less with each other. You can design against this.

- **Cap sessions.** Thirty to forty-five minutes, or a fixed batch of 30 items. Quality at the end of a three-hour session is not the quality at the start.
- **Shuffle order**, per reviewer, so that position in the queue does not correlate with the label.
- **Seed known items.** Mix in a few items whose adjudicated label you already have. If a reviewer starts missing them, pause and talk.
- **Keep measuring agreement.** If kappa on the 20% overlap slides from 0.78 to 0.6, recalibrate with a short session on recent disagreements.
- **Show reviewers what their work changed.** "Your nine wrong-jurisdiction notes became a new check, and it caught 14 answers last week" is the difference between an expert who keeps reviewing and one who stops replying.

## Tool walkthrough: LangSmith annotation queues

Everything above was done with JSONL files and scripts. A hosted tool replaces the parts that are tedious to build: the review screen, assigning items to reviewers, and storing labels next to the traces they refer to. This walkthrough uses LangSmith, an observability and evaluation platform from the LangChain team, whose **annotation queues** are its version of a review queue. Braintrust and Langfuse offer comparable human-review features; Label Studio is an open-source option when all you need is the labelling screen.

The steps below were written from the LangSmith documentation as checked in November 2026 and were **not executed for this book** (no account or API key was available). Pages used: `https://docs.langchain.com/langsmith/annotation-queues`, `https://docs.langchain.com/langsmith/annotation-queues-sdk`, `https://docs.langchain.com/langsmith/feedback-data-format`, `https://docs.langchain.com/langsmith/export-traces` and `https://reference.langchain.com/python/langsmith/client/Client/list_feedback`. The API changes often; check the pages before copying.

Two vocabulary differences from this book, noted in chapter 2: LangSmith calls one step inside a trace a *run*, and calls every score or label *feedback*. A human label is feedback with a *key* (the criterion name), a *score* or *value*, and a *comment*.

**1. Define the labels and create the queue with a rubric.** In the UI: **Annotation Queues**, then **+ Annotation Queue**. You give it a name and description, write **Instructions** (shown beside every item, so this is where the guideline goes) and add one **feedback rubric** per label, each with a description; categorical labels take a description per category. Under collaborator settings you choose the number of reviewers per run and can enable reservations, which lock an item to one reviewer for a set time. The documentation shows the same setup through the Python SDK:

```python
from langsmith import Client

client = Client()

client.create_feedback_config(
    "correctness",
    feedback_config={
        "type": "categorical",
        "categories": [
            {"value": 1, "label": "Pass"},
            {"value": 0, "label": "Fail"},
        ],
    },
)
client.create_feedback_config("notes", feedback_config={"type": "freeform"})

queue = client.create_annotation_queue(
    name="Lexa answer review",
    description="Pass/fail on contract-clause answers, guideline v2",
    rubric_instructions="Would you be content for a client to act on this answer as written? "
    "Rules 1-5 and worked examples: see guideline v2.",
    rubric_items=[
        {
            "feedback_key": "correctness",
            "description": "Pass or fail under guideline v2",
            "value_descriptions": {
                "Pass": "A client could act on this answer as written",
                "Fail": "Breaks rule 1, 2 or 4",
            },
            "is_required": True,
        },
        {"feedback_key": "notes", "description": "One line for every fail", "is_required": False},
    ],
)
```

For calibration rounds, set two reviewers per run to get the double labels kappa needs.

**2. Send runs to the queue.** The application must already be sending traces to LangSmith. From the **Traces** or **Runs** tab, select rows with the checkboxes and choose **Add to Annotation Queue** (the documentation gives a limit of 100 runs per action). An automation rule can add matching runs as they arrive, which is the hosted equivalent of the filter functions in `queue_sampler.py`. To add runs chosen by your own sampler, the documentation shows this call (reproduced from the docs page, including its use of `await` on the client's `runs` and `annotation_queues` namespaces):

```python
run = await client.runs.retrieve(
    run_id=run_id,
    project_id=project_id,
    selects=["ID", "PROJECT_ID", "START_TIME"],
)
response = await client.annotation_queues.items.create(
    str(queue.id),
    items=[
        {
            "item_type": "RUN",
            "run_id": run_id,
            "project_id": project_id,
            "start_time": run.start_time,
        }
    ],
)
```

The reference pages note that older methods for listing runs and adding them by `run_ids` are deprecated, with removal from LangSmith Cloud scheduled for 31 January 2027, so prefer the form above.

**3. Review.** Reviewers open the queue and work through items one at a time: read the run, score each rubric item, add a note, mark the item **Done**. A reviewer can also choose **Add to Dataset** to turn the item into a test case on the spot.

**4. Read the feedback back out.** Labels are stored as feedback on the runs. The SDK reference documents `list_feedback`, which takes `run_ids` and `feedback_key` filters and yields feedback objects whose documented fields include `run_id`, `key`, `score`, `value`, `comment` and `feedback_source` (which records who gave it):

```python
rows = []
for fb in client.list_feedback(run_ids=run_ids, feedback_key=["correctness"]):
    rows.append({"answer_id": str(fb.run_id), "label": "pass" if fb.score == 1 else "fail", "note": fb.comment or ""})
```

Add the reviewer from `feedback_source` to each row and the result has the same shape as `labels_round1.jsonl`, so `raw_agreement`, `cohens_kappa` and the disagreement report run on it unchanged.

The tool replaces the review screen, the queue, reviewer assignment and label storage, and adds labels attached to the full trace. It does not write the guideline, decide what to sample, compute kappa or adjudicate.

## Common mistakes

- **Starting with an automated judge and no human labels.** The judge's rubric is then a guess, and there is nothing to check it against.
- **Using engineers as stand-ins for domain experts.** The labels come out confident and miss the failures that matter, such as the wrong-jurisdiction answers.
- **Giving reviewers a one-line instruction.** It leaves partial answers, style and scope undefined, and each reviewer fills the gaps differently.
- **Reporting raw agreement only.** With lopsided labels, 90% agreement can be worse than chance. Report kappa next to it.
- **Blaming the reviewers for low agreement.** Read the disagreements. They almost always point at a missing rule.
- **Estimating pass rate from a targeted queue.** Items chosen because they looked wrong fail more often. Use the random share.

## Summary

Human labels are the reference that code-based scorers and LLM judges are measured against, so they have to be right, and "right" has to be written down. In specialist domains the reviewers must be domain experts, because the costly failures are invisible to anyone else. Give reviewers a guideline with rules and worked examples, ask for a binary label and a note, and make each item take a minute or two. Have two people label the same items and compute Cohen's kappa; when it is low, the disagreements show which rule is missing. Rewrite, measure again, and let one accountable owner adjudicate what remains. Lexa went from a kappa of 0.41 to 0.78 by defining what "correct" means for a partial answer, and the adjudicated labels then showed that the judge caught none of nine wrong-jurisdiction answers. Decide what enters the review queue deliberately, keep a random share, do the cost arithmetic before you ask for expert time, and feed the notes back into rubrics, examples and test cases.

## Terms introduced

- **human review**: a person reading a system's output and recording a verdict on it.
- **annotation**: the label, and any note, that a reviewer records for one item.
- **annotator**: a person who labels outputs; also called a reviewer or labeller.
- **inter-annotator agreement**: a measure of how consistently different reviewers label the same items.
- **Cohen's kappa**: agreement between two reviewers corrected for the agreement expected by chance, where 1 is perfect and 0 is chance level.
- **review queue**: the ordered list of items waiting for human review, with the rule that decides which items enter it.
- **domain expert**: a person with professional knowledge of the subject the system works in, such as a practising lawyer or physician.
- **labelling guideline**: the written instruction, with rules and worked examples, that tells reviewers how to turn an output into a label.
- **adjudication**: a designated person deciding the final label for items on which reviewers disagreed.

## Interview questions

**1. Two reviewers agree on 90% of items. Is that good?**
It depends on the label distribution. If both pass about 95% of items, chance agreement is about 90.5%, so 90% is no better than luck. I would compute Cohen's kappa, which subtracts chance agreement, and I would look at the 2×2 table to see whether they ever agree on a failure. I would only trust the labels as a reference with kappa somewhere above 0.6 to 0.75 and after reading the disagreements.

**2. Your reviewers' kappa is 0.4. What do you do?**
I treat it as a problem with the guideline. I list every disagreement with both reviewers' notes, look for a pattern (one-sided thresholds, one category of item), and usually find an undefined term such as what counts as "correct" for a partial answer. The owner of quality rewrites the guideline with explicit rules and worked examples drawn from those disagreements, the reviewers label again, and I measure again, ideally on a fresh batch.

**3. Why would you use pass/fail labels instead of a 1–5 scale?**
The points on a scale are not defined, so reviewers use them differently and agreement drops; the middle of the scale lets people avoid a decision; and a release decision needs a pass/fail threshold anyway. A binary label with a free-text note forces the decision and keeps the detail in the note, where it can be turned into failure categories. I would use a scale only with an anchored example for each point, or use pairwise comparison when choosing between two versions.

**4. When do you need a domain expert rather than an engineer to review outputs?**
When the important failures require professional knowledge to see. In a legal assistant, an engineer can check that a citation exists but not that the answer applies the law of the wrong jurisdiction. In those domains the expert defines "correct", produces the calibration labels and owns the guideline. Engineers still review for failures visible without specialist knowledge, such as truncation, format errors and wrong tool calls.

**5. You can afford 60 human reviews a week. How do you choose them?**
I reserve about a quarter for a uniform random sample, because that is the only unbiased estimate of quality and the only way to find failures no scorer knows about. The rest goes, in order, to items where the judge contradicts an existing human signal, items where the judge and a code-based scorer disagree, and items where the judge has low confidence. I record why each item was queued, hide it from the reviewer, and compute the pass rate from the random share only.

**6. How do you resolve disagreements between reviewers, and who decides what "good" means?**
One named person with the domain knowledge and the authority adjudicates: they read both notes, decide, and write the reason into the guideline as a rule or example. I avoid majority vote and dropping disputed items, because the first gives a label without a reason and the second removes the hard cases. The same person owns the definition of quality; a committee produces slow, inconsistent standards.

**7. How do human labels connect to an LLM judge?**
The adjudicated labels are the judge's calibration set: I compare the judge's verdicts with them overall and per failure category. Recurring reviewer notes become rubric lines, and worked examples from the guideline become examples in the judge prompt. Then I re-measure against the labels, and later against fresh ones, because a judge tuned on a fixed set can overfit to it.

**8. How would you estimate the cost of a review round?**
Cases × reviewers per case × minutes per case ÷ 60 × hourly rate, plus adjudication time for the expected share of disagreements, plus setup time for the guideline. For 80 answers double-labelled at 3 minutes and $200 an hour, that is 8 hours and about $1,600 of labelling before adjudication. I also check calendar time against the hours experts can actually give per week, since that is usually the binding limit, and I look for ways to cut minutes per case before adding reviewers.

## Exercises

Solutions are in `code/ch07/solutions/`.

1. **A high-agreement table with a bad kappa.** By hand, compute raw agreement, chance agreement and kappa for 100 items where both reviewers pass 90, each fails 5 that the other passed, and none is failed by both. Check your answer with `cohens_kappa`. Explain in one sentence why kappa is negative. (`ex1_kappa_paradox.py`)
2. **Where the reviewers disagree.** Using `adjudicated.jsonl` and both label files, compute agreement between Priya and Daniel separately for each final category, in round 1 and round 2. Then count how many disagreements in each round have a note about an omission. Which category is still the weakest after the rewrite? (`ex2_where_they_disagree.py`)
3. **Plan a review for Journa.** Two physicians at $150 an hour, three hours a week each, will review 300 clinical notes; an adjudicator costs $220 an hour and you expect 15% disagreement. Use `ReviewPlan` to compare full double-labelling with 20% overlap at 4 minutes per note, then see what happens if a side-by-side screen cuts the time to 90 seconds. (`ex3_journa_cost.py`)
4. **Test the agreement functions.** Write `pytest` tests for `raw_agreement` and `cohens_kappa`: perfect agreement gives 1, independent labels give 0, opposite labels give −1, the chapter's round-1 table gives 0.41, and three label values work. Run them with `python -m pytest ch07/solutions/test_agreement.py -q`. (`test_agreement.py`)
5. **Write a guideline.** Pick ten Helpline answers from `code/ch08/data/traces.jsonl` (chapter 8's data) and write a one-page labelling guideline for them: the test in one sentence, three to five rules, and three worked examples including one pass that looks like a fail. Ask a colleague to label the ten items with it and compute your kappa. There is no single right answer; compare the structure of yours with `code/ch07/data/guideline_v2.md`.
