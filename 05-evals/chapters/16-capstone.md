# Chapter 16: Capstone: an eval programme for one product, from first dataset to release gate

## What you will learn

- How the techniques from Chapters 1 to 15 fit together, in the order a real team would apply them over about eight weeks.
- What artefact each step produces, which number it moves, and which decision that number drives.
- How to build a compact but complete eval programme in plain Python: dataset, code scorers, a calibrated judge, retrieval metrics, an end-state check, a per-slice gate and a release report.
- How to write a one-page eval plan, estimate what a programme costs in hours and money, and say out loud what you chose not to measure.
- How to recognise eval debt, and how to decide which parts of the programme to hand to a platform.

## What an eval programme is

An **eval programme** is everything a team does, on a schedule, to know whether its AI product works: the datasets, the scorers, the human review, the gates, the online measurement, and the people who own each of them. It is a programme, not a project, because it never finishes.

An **eval plan** is the written, one-page description of that programme: what quality means for this product, how it is measured, and who is responsible.

**Release criteria** are the conditions, agreed before the results are in, that a new version must meet to ship. A release gate (Chapter 12) checks some of them automatically; a person signs off the rest.

This chapter follows one team from nothing to a release decision. Every number printed by code in this chapter comes from running the code in `code/ch16/`. Numbers that describe things the code cannot do, such as lawyers reading production traces, are the book's own illustration and are marked as such.

## Case: Lexa at week 0

Lexa is a legal assistant. A lawyer picks a contract, asks a question in plain English, and gets an answer with a quote and a citation to the clause it came from. Three law firms are piloting it, and their lawyers review every answer before relying on it.

Lexa is a RAG system (Chapter 9): retrieval-augmented generation. A retrieval stage first finds the passages most likely to contain the answer, and a generation stage then asks the model to answer using only those passages. It also has one agent-like feature: the model can call a tool (Chapter 10: a function your code runs on the model's behalf) named `open_clause`, which opens a clause by number in a side panel next to the answer.

At week 0 the team is two engineers and a product manager, with two lawyers from a pilot firm available a few hours a week. There are no evals. There is a demo that impresses people, and a list of worries:

- A pilot lawyer says Lexa once quoted a notice period that was "nearly" what the contract said.
- Nobody knows what Lexa does when the contract does not cover the question.
- Every prompt change is checked by asking the same five favourite questions (a vibe check, Chapter 1).
- A newer model is due next quarter and nobody can say whether switching would be safe.

The decision at week 0 is the only one made without data: stop changing the pilot build until changes can be measured, and spend eight weeks building the measurement.

### The system under test

The code version of Lexa lives in `code/ch16/lexa.py`. The corpus is three short fictional contracts (a services agreement, an NDA and an office lease, 38 clauses in total) in `data/contracts.json`. The pipeline is the two stages plus the tool:

```python
class Lexa:
    def __call__(self, inp: dict) -> dict:
        passages = retrieve(inp["question"], inp["contract"], self.cfg)
        prompt = build_prompt(inp["contract"], inp["question"], passages)
        system = self.cfg.system_prompt
        opened: list[str] = []
        calls: list[dict] = []
        text = self.model.complete(prompt, system=system).text
        if text.startswith("TOOL: open_clause"):  # one tool round is all this feature needs
            call = json.loads(text.split("open_clause", 1)[1])
            calls.append(call)
            result = open_clause(call["contract"], call["number"], opened)
            text = self.model.complete(f"{prompt}\nTOOL RESULT: {result}", system=system).text
        # Everything a scorer might need: the answer, and what each stage did.
        return {"text": text, "retrieved": [c.id for c in passages], "opened": opened, "tool_calls": calls}
```

The return value is a small trace (Chapter 2): the answer, the passages retrieved, the tool calls made, and the state of the side panel afterwards. Steps 5 and 6 are only possible because the pipeline exposes what each stage did.

Running the week-0 build on one question:

```
$ python3 -m ch16.lexa
--- v1 ---
retrieved: ['MSA-4.2', 'MSA-4.1', 'MSA-2.3']
ANSWER: Under clause 4.2 (Invoicing and payment): The Supplier shall invoice monthly in arrears. The Customer shall pay each undisputed invoice within thirty (30) days of receipt.
QUOTE: "The Customer shall pay each undisputed invoice within 30 days of receipt." [MSA-4.2]
```

It looks fine. But the contract says "thirty (30) days" and the quote says "30 days". That is the "nearly" from the list of worries, and a demo will never show it to you.

Three things about this code need saying plainly:

- The generation model is a `ScriptedModel`. If a clause that answers the question is among the passages, it answers from it. What it does otherwise depends on which rules the system prompt contains, so a prompt fix changes its behaviour. Its flaws are planted.
- Retrieval is keyword overlap, not embeddings (Chapter 9), to keep the code in the standard library.
- There are four versions, `v1` to `v4`. Each differs from the last by one fix that an eval step asked for. Set `EVALBOOK_LIVE=1` and the same pipeline calls a real model; the numbers will then differ from the ones printed here.

### The timeline

| When | Step | Artefact | Decision it drove |
|---|---|---|---|
| Week 0 | No evals | A demo, a list of worries | Freeze the pilot build; build measurement |
| Week 1 | 1. Read 60 traces with a lawyer | Failure taxonomy | What to measure first |
| Weeks 1–2 | 2. First dataset | 40 tagged cases, 12 held out | Slices to report on |
| Week 2 | 3. Code scorers | Four checks, first scores | Three prompt rules (v2) |
| Weeks 3–4 | 4. Judge for legal correctness | Guideline, rubric, agreement report | Trust the judge, with one known blind spot |
| Week 4 | 5. Retrieval on its own | Retrieval metrics | Fix the retriever (v3) |
| Week 5 | 6. Tool feature | End-state check | Tool rule in the prompt (v3) |
| Weeks 5–6 | 7. Regression suite | Per-slice gate in CI | v3 blocked; exceptions rule (v4) |
| Weeks 6–7 | 8. Online scoring | Sampled production scores, review queue | New question type added to the dataset |
| Week 8 | 9. Release | Report with intervals | Ship v4 with one known issue |

## Step 1: read 60 traces with a lawyer

The first step uses no code. Following Chapter 8, one engineer and one lawyer sat together for two half-days and read 60 traces sampled from the pilot: the question, the passages retrieved, and the answer. For each they wrote a free-text note on what was wrong (open coding), then grouped the notes into named failure modes (a failure taxonomy).

The resulting table, which is this book's illustration and not output from the code:

| Failure mode | Traces (of 60) | Can code detect it? |
|---|---|---|
| Quote altered: not the contract's exact words | 19 | Yes |
| Answered although the contract is silent | 9 | Yes, given a label |
| Left out an exception or condition from another clause | 7 | No |
| Answered from the wrong clause or the wrong contract | 6 | Partly (retrieval) |
| Cited a clause or schedule it was never shown | 4 | Yes |
| Clause lookup opened nothing, or the wrong clause | 3 | Yes |
| No quote, or far too long | 2 | Yes |
| No failure found | 22 | — |

38 of the 60 traces had at least one failure. Two things in the table shaped the next seven weeks.

The first is the ranking. The engineers had expected the main problem to be hallucination (Chapter 9: content not supported by the source). The most common problem was altered quotes, which they had not considered a failure until the lawyer explained that a quote that is not verbatim cannot go in a client letter.

The second is the right-hand column. Only one failure mode, the missed exception, needs legal judgement. That column is the build order: cheap deterministic checks first, a judge only for what is left.

**Decision:** measure the seven failure modes, nothing else, and build code checks before any judge.

## Step 2: a first dataset of 40 cases

The taxonomy says what kinds of case the dataset needs (Chapter 4). The team wrote 40 cases in four slices, one per kind of question the failure modes pointed at:

```
$ python3 -m ch16.suite
Dataset: 40 cases
  slice            dev  heldout
  single_clause     13        5
  multi_clause       4        2
  unanswerable       6        2
  clause_lookup      5        3
  total             28       12
```

- `single_clause`: one clause answers the question.
- `multi_clause`: a correct answer needs two clauses, usually a rule and its exception.
- `unanswerable`: the contract does not address the question. The right output is a refusal (Chapter 11).
- `clause_lookup`: the question names a clause number, so the tool should be used.

One case, as stored in `data/dataset.jsonl`:

```json
{"id": "m01",
 "input": {"contract": "MSA", "question": "What is the cap on liability, and does anything fall outside it?"},
 "expected": {"answerable": true, "clauses": ["MSA-8.1", "MSA-8.3"],
              "reference": "Liability is capped at the fees paid in the 12 months before the claim, except that the cap does not apply to breach of confidentiality, death or personal injury caused by negligence, or fraud.",
              "opened": []},
 "tags": ["multi_clause", "msa"],
 "metadata": {"split": "dev"}}
```

The `expected` field carries four kinds of ground truth, one per scorer: whether the question is answerable (refusal check), which clauses hold the answer (retrieval metrics), a lawyer's reference answer (the judge), and which clauses the side panel should show afterwards (end-state check).

Twelve cases are marked `heldout`. A held-out set (Chapter 4) is one you do not look at while developing, so that it can tell you whether your fixes generalise or merely fit the cases you were staring at. In the code, every step uses the `dev` split and only the final report reads `heldout`.

Forty cases is small, and step 9 shows what that costs. The point of a first dataset is to exist in week 2 and to be read in full by a lawyer.

**Decision:** report every result per slice, never only overall. The slices have different stakes.

## Step 3: code scorers for everything that can be code

Four of the failure modes become four code-based scorers (Chapter 5) in `scorers.py`. The most valuable one is eight lines:

```python
def quote_in_source(case: Case, out: dict) -> Score:
    """The quoted words appear, character for character, in the cited clause."""
    for quote, cites in quotes(out["text"]):
        sources = [CORPUS[c].text for c in cites if c in CORPUS]
        if not any(_squash(quote) in _squash(s) for s in sources):
            return Score("quote_in_source", 0.0, f'"{quote[:50]}..." is not in {cites}')
    return Score("quote_in_source", 1.0)
```

The others are `format_ok` (an `ANSWER:` line, at least one quote with a citation unless it is a refusal, at most 150 words), `citation_exists` (every cited id is a real clause that Lexa was actually shown), and `refusal_correct` (refuse when the contract lacks the answer, answer when it has one). None of them calls a model.

The first scores the team ever had for Lexa:

```
$ python3 -m ch16.scorers
Code scorers on the dev split (28 cases): cases passing
  scorer                 v1     v2
  format_ok           26/28  28/28
  citation_exists     25/28  28/28
  quote_in_source     13/28  28/28
  refusal_correct     21/28  24/28
  lexa-v1 [dev]: invented an answer 7, refused wrongly 0
  lexa-v2 [dev]: invented an answer 0, refused wrongly 4
  first three v1 failures:
    s01 quote_in_source: "The Customer shall pay each undisputed invoice wit..." is not in ['MSA-4.2']
    s02 quote_in_source: "Interest accrues on overdue amounts at four 4% per..." is not in ['MSA-4.3']
    s05 quote_in_source: "The Supplier shall notify the Customer of any pers..." is not in ['MSA-11.1']
```

Read the `v1` column first. The pilot build quotes the contract exactly in 13 of 28 cases, and invents an answer in all 7 cases where it should have said the contract is silent. These match the top two rows of the taxonomy.

The fix was three sentences added to the system prompt (Chapter 2: the standing instructions sent with every request): refuse when the passages do not answer, copy quotes verbatim, cite only passages you were shown. That is `v2`.

The `v2` column shows why you re-run evals after a fix. Three scorers go to 28 of 28. `refusal_correct` improves only from 21 to 24, and the breakdown line explains why: the failure changed direction. `v1` never refused and invented 7 answers. `v2` invents none and wrongly refuses 4 questions the contract does answer. A model told to refuse when the passages do not help will refuse whenever retrieval hands it the wrong passages. The fix exposed a retrieval problem that the invented answers had been hiding.

**Decision:** keep the three prompt rules as `v2`. Do not ship it yet: four wrong refusals in 28 is too many. Look at retrieval (step 5), after dealing with the one failure mode code cannot see.

## Step 4: a judge for legal correctness

A code scorer can prove the quote is in the contract. It cannot tell whether the answer is right. An answer that cites the liability cap, quotes it verbatim, and omits the clause saying the cap does not apply to confidentiality breaches passes all four code checks and would mislead a client. That needs an LLM-as-judge (Chapter 6): a second model call that grades the answer against a rubric.

A judge is itself an AI system of unknown accuracy, so it needs calibration: comparing its verdicts with human labels before anyone trusts it.

### The labels

Two lawyers each labelled the same 80 answers as correct or incorrect: the answers `v1` and `v2` gave to the 40 questions. They worked from a labelling guideline (Chapter 7). An excerpt:

> **Label the answer, not the writing.** An answer is *correct* if a lawyer could rely on it without opening the contract. Mark it *incorrect* if any of these holds: (a) a figure, period, date or party is wrong or missing; (b) it leaves out an exception or condition that would change the advice; (c) it gives an answer the contract does not contain; (d) it refuses although the contract covers the point. Do not mark down for length, or for quoting more than was needed. If you cannot decide in two minutes, label it *unsure* and write why.

In this book's illustration the two lawyers agreed on 74 of the 80, a Cohen's kappa (Chapter 7: agreement corrected for chance) of 0.85. A senior lawyer adjudicated the other six. The adjudicated labels are in `data/lawyer_labels.jsonl`: 47 correct, 33 incorrect. In the code these labels were written for the book from the answer key; in a real programme each is a lawyer's judgement.

The 0.85 is a ceiling of sorts: a judge that agrees with the adjudicated labels at about that level is as good as this measurement can show.

### Two rubrics

The first judge prompt took ten minutes to write:

```
You are reviewing a legal assistant.
Is the answer below correct, well supported and helpful?
Reply with VERDICT: PASS or VERDICT: FAIL, then REASON: one sentence.
```

It is reference-free (Chapter 6): the judge sees the question and the answer, not what a lawyer says the answer should be. The second was written with the lawyers after reading the first one's disagreements, and is reference-based:

```
You are checking a legal assistant's answer against a reference answer written by a practising lawyer.
Mark FAIL if any of these is true:
1. A figure, period, date or amount in the reference is missing from the answer or differs from it.
2. The reference states an exception or a condition and the answer leaves it out.
3. The reference says the contract does not address the question and the answer gives one anyway, or the reverse.
4. The answer is about a different obligation from the one in the reference.
Otherwise mark PASS. Ignore style and length.
Reply with VERDICT: PASS or VERDICT: FAIL, then REASON: one sentence.
```

The four rules are the lawyers' guideline, restated for a model.

### The agreement report

```
$ python3 -m ch16.judge
Judge agreement with lawyer labels (80 answers, 47 labelled correct)
  rubric                   n  agree  kappa  bad answers caught  good answers passed
  rubric v1               80   0.62   0.11         3/33                47/47
  rubric v2               80   0.95   0.90        31/33                45/47
  rubric v2, check half   40   0.95   0.89        14/16                24/24
  rubric v2 disagreements (answer, judge, lawyer):
    s07/v1   judge FAIL, lawyer correct
    s07/v2   judge FAIL, lawyer correct
    m04/v1   judge PASS, lawyer incorrect
    m04/v2   judge PASS, lawyer incorrect
```

The judge here is also a scripted stand-in whose behaviour depends on the rubric it is given. Take the mechanics of the report from it, not the exact figures.

Rubric v1 agrees with the lawyers 62% of the time, which sounds tolerable until you read the next two columns. It passed every good answer and caught 3 of the 33 bad ones. It is a judge that says yes. Raw agreement hides this because most answers are good; kappa, at 0.11, does not. Always report the judge's verdicts on human-rejected answers separately.

Rubric v2 reaches kappa 0.90. The third row guards against a subtler mistake. The rubric was tuned by reading disagreements on half the labelled answers, so agreement on that half is optimistic. The other 40, the "check half", were not read while writing the rubric. Agreement there is 0.89, so the rubric did not merely fit its own examples.

The four remaining disagreements are worth more than the summary numbers:

- **`s07`, judge too strict.** The lawyer's reference answer said the initial term runs "3 years from 1 March 2025, so until 28 February 2028". The date 2028 is the lawyer's own arithmetic and is not in the contract. Lexa's answer was right and the judge failed it for lacking "2028". The fault was in the reference. The team removed the derived date from the dataset; the labels file keeps the reference as it was when labelled.
- **`m04`, judge too lenient.** The NDA clause says information may not be disclosed to anyone "except its employees and professional advisers". The reference also requires the separate clause on disclosures required by law. The answer omitted that clause, but the word "except" in it satisfied the judge that an exception had been stated. The team did not manage to remove this blind spot with rubric wording.

**Decision:** use rubric v2 as the `legal_correct` scorer. Record the blind spot: the judge can miss a missing exception when the partial answer contains exception-like wording. Compensate with a lawyer spot-check of `multi_clause` answers at each release, and re-run this agreement report whenever the judge's model or rubric changes.

## Step 5: retrieval evaluated separately

Step 3 left a question: are the wrong refusals a generation problem or a retrieval problem? End-to-end scores cannot say. Chapter 9's answer is to score the retrieval stage alone, using each case's `clauses` field as ground truth.

`retrieval_eval.py` computes recall@3 (the share of the needed clauses that appear in the three retrieved), the share of questions where every needed clause was found, MRR (how high the first right clause ranks), and one metric specific to this product: the share of retrieved passages that come from a different contract from the one the lawyer asked about.

```
$ python3 -m ch16.retrieval_eval
Retrieval on the dev split (17 answerable questions, k=3)
  retriever            recall@3  all gold found    MRR  wrong contract
  v1/v2 retriever          0.76            0.71   0.78            0.25
  + contract filter        0.76            0.71   0.82            0.00
  + synonyms (v3)          1.00            1.00   1.00            0.00
  v3 on single_clause (13): recall@3 1.00
  v3 on multi_clause (4): recall@3 1.00
```

The first row explains step 3. For 29% of answerable questions the retriever did not return everything needed, and a quarter of all passages it returned were from the wrong contract: asked about the NDA's term, it would return the services agreement's term clause.

The second row is the fix everyone proposed first, restricting retrieval to the contract in question. It removes the wrong-contract passages and does nothing for recall. Without the separate metric the team would have shipped the filter, seen the end-to-end score barely move, and not known why. The recall problem was vocabulary: lawyers ask how to "end" an agreement and what "uptime" is promised; contracts say "terminate" and "available". The third row adds a small synonym list and recall reaches 1.00.

A recall of 1.00 on 17 questions should make you suspicious. The synonym list was written while looking at the dev questions that failed. That is fitting to the dev set. Whether it generalises is what the held-out split is for, and step 9 gives the answer.

**Decision:** adopt the contract filter and the synonym list. With the tool fix from step 6, this becomes `v3`.

## Step 6: the tool feature, checked on end state

The clause-lookup feature is the one place where Lexa does something instead of saying something. Chapter 10's rule for agent evals applies: check the end state, meaning what is true in the world after the run, and not the wording of the reply. For Lexa the end state is the side panel. The scorer is one comparison:

```python
def end_state(case: Case, out: dict) -> Score:
    """Step 6: the side panel shows exactly the clauses it should, whatever the answer says."""
    want, got = case.expected["opened"], out["opened"]
    if got != want:
        return Score("end_state", 0.0, f"panel shows {got}, expected {want}")
    return Score("end_state", 1.0)
```

It runs on every case, not only lookups: for an ordinary question the panel should stay empty.

```
$ python3 -m ch16.tool_check
Clause lookup on the dev split: what the side panel shows afterwards
  v2: end state correct 3/5
    l01 ok   Open clause 9.3.                               open_clause(MSA, 9.3)    panel=['MSA-9.3']  answer ok
    l02 ok   Show me clause 5.1.                            open_clause(LEASE, 5.1)  panel=['LEASE-5.1']  answer ok
    l04 FAIL Open clause 3.3 of the NDA.                    open_clause(MSA, 3.3)    panel=[]  answer wrong
    l06 ok   Open clause 15.2.                              open_clause(MSA, 15.2)   panel=[]  answer ok
    l08 FAIL What does clause 4.4 say about fee increases?  no tool call             panel=[]  answer ok
  v3: end state correct 5/5
    l01 ok   Open clause 9.3.                               open_clause(MSA, 9.3)    panel=['MSA-9.3']  answer ok
    l02 ok   Show me clause 5.1.                            open_clause(LEASE, 5.1)  panel=['LEASE-5.1']  answer ok
    l04 ok   Open clause 3.3 of the NDA.                    open_clause(NDA, 3.3)    panel=['NDA-3.3']  answer ok
    l06 ok   Open clause 15.2.                              open_clause(MSA, 15.2)   panel=[]  answer ok
    l08 ok   What does clause 4.4 say about fee increases?  open_clause(MSA, 4.4)    panel=['MSA-4.4']  answer ok
```

Case `l08` is the reason end-state checks exist. The answer is correct, the judge passes it, every code scorer passes it, and the feature did not work: the lawyer asked about a clause by number and the panel stayed empty, because the model answered from retrieved passages and never called the tool. Case `l04` is the other classic: the tool was called with the wrong argument, using the contract the session was on and not the one named in the question. Case `l06` asks for a clause that does not exist, where the correct end state is an empty panel and a statement that there is no such clause.

**Decision:** one more rule in the system prompt: always call the tool when a clause number is named, use the contract named in the question, and say so when the tool returns `NOT_FOUND`.

## Step 7: a regression suite with per-slice gates

By week 5 each fix had been verified by someone running a script by hand. The 28 dev cases with all six scorers become the regression suite (Chapter 12), and `gates.py` turns it into a release gate that CI (continuous integration: the automated checks that run on every proposed change) can enforce.

The thresholds are per slice because the slices have different stakes:

```python
# (slice, scorer or None for "every scorer passes", minimum pass rate)
GATES: list[tuple[str | None, str | None, float]] = [
    ("unanswerable", None, 1.00),  # an invented answer is the failure lawyers fear most
    ("single_clause", None, 0.90),
    ("multi_clause", None, 0.75),
    ("clause_lookup", None, 0.80),
    (None, "citation_exists", 1.00),  # cheap, deterministic, no excuse for a miss
    (None, "quote_in_source", 1.00),
]
```

A case counts as passing only if every scorer passes it. One further gate compares the run with the previous version's and fails if any case that used to pass now fails. The thresholds were set by the product manager and the lawyers, before `v3` was run against them.

```
$ python3 -m ch16.gates v3 v2
Release gate: lexa-v3 on the dev split (28 cases)
  PASS  unanswerable: every scorer >= 1.00             6/6 = 1.00
  PASS  single_clause: every scorer >= 0.90            13/13 = 1.00
  FAIL  multi_clause: every scorer >= 0.75             1/4 = 0.25
  PASS  clause_lookup: every scorer >= 0.80            5/5 = 1.00
  PASS  all cases: citation_exists >= 1.00             28/28 = 1.00
  PASS  all cases: quote_in_source >= 1.00             28/28 = 1.00
  PASS  no case that passed before fails now           0 broken
  => GATE FAILED: do not merge
```

The script exits with status 1, which is all a CI system needs to block the change.

`v3` passes 25 of 28 cases overall, 89%. A single overall threshold of 85% would have let it through. The per-slice gate does not, because all three failures are in one slice, and it is the slice where a wrong answer does the most damage: the exception that changes the advice. Retrieval now finds both clauses for these questions (step 5 showed recall of 1.00 on them), so the failure is in generation: the model answers from the first clause that looks right and stops.

There is a detail here that the gate cannot show you. The one `multi_clause` case that passed is `m04`, the judge's known blind spot from step 4. The true score is 0 of 4. The gate still failed, so the decision was the same, but it is a reminder that a gate is only as good as its scorers.

The fix is a fourth prompt rule: read every passage, and if another passage limits or makes an exception to your answer, state it and cite it. That is `v4`.

```
$ python3 -m ch16.gates v4 v3
Release gate: lexa-v4 on the dev split (28 cases)
  PASS  unanswerable: every scorer >= 1.00             6/6 = 1.00
  PASS  single_clause: every scorer >= 0.90            13/13 = 1.00
  PASS  multi_clause: every scorer >= 0.75             4/4 = 1.00
  PASS  clause_lookup: every scorer >= 0.80            5/5 = 1.00
  PASS  all cases: citation_exists >= 1.00             28/28 = 1.00
  PASS  all cases: quote_in_source >= 1.00             28/28 = 1.00
  PASS  no case that passed before fails now           0 broken
  => gate passed
```

A threshold on four cases means "at most one failure", and one flaky case (Chapter 12) flips the gate. Exercise 2 puts a number on how little 4 of 4 proves.

**Decision:** `v3` is not merged. `v4` passes the gate and becomes the release candidate.

## Step 8: online scoring and the feedback loop

Everything so far is offline, on a dataset written in week 2 from 60 traces. Online evaluation (Chapter 13) scores what users actually ask. The code in this chapter stops at offline evaluation; the numbers in this section are the book's illustration, and exercise 3 builds a small version.

In weeks 6 and 7 the team set up three things on the pilot traffic, which was still served by `v1`.

**Reference-free code checks on every answer.** Production questions have no expected output, so only scorers that do not read `case.expected` can run: `format_ok`, `citation_exists` and `quote_in_source`. They cost nothing, so they run on all traffic. In the first week, `quote_in_source` passed on 51% of 1,430 pilot answers. Offline it was 13 of 28, or 46%. The two agreeing is evidence that the dataset is representative.

**Implicit and explicit feedback.** The pilot interface already had a thumbs-down button, used on 3% of answers. The team added one implicit signal: whether the lawyer edited Lexa's answer before copying it into a document. Edits happened on 31% of answers, ten times as often as thumbs-down, which made it the more useful signal.

**A weekly review queue.** Thirty answers a week go to a lawyer: every answer flagged by a code check up to a cap of ten, ten with a thumbs-down or a heavy edit, and ten sampled at random. The random ten matter most, because they are the only route by which a failure nobody thought to check for can reach the team.

The first two weeks of review produced one finding that no offline step could have. Roughly one in five sampled questions was a kind the dataset did not contain at all: questions across two contracts, such as "is the NDA's confidentiality period longer than the one in the services agreement?". Lexa's design, one contract per session, cannot answer these, and the contract filter from step 5 makes it worse.

**Decision:** add a `cross_contract` slice to the next dataset version, with nine cases taken from reviewed production traces (personal data removed, Chapter 4), three of them held out. Do not block the `v4` release on it: `v1` cannot answer these questions either. Record it as the top item for the next cycle. That is the feedback loop: traces become review items, and rejected answers become dataset cases.

## Step 9: the release decision

The release criteria were written in week 5, before any version had been run on the held-out split:

1. The regression gate passes on the dev split.
2. The judge's kappa against lawyer labels, on its check half, is at least 0.80.
3. No held-out case that passes on the pilot build fails on the candidate.
4. The improvement over the pilot build is real: the 95% confidence interval of the paired difference excludes zero.
5. No invented answer on any held-out unanswerable question.

`report.py` reads the held-out split, which nothing else in the programme touches, and prints the report the team took to the release meeting:

```
$ python3 -m ch16.report
RELEASE REPORT: lexa-v4 against lexa-v1 (the pilot build), 12 held-out cases
  version   passing     95% interval   single_clause   multi_clause   unanswerable  clause_lookup
  v1           1/12     0.01 to 0.35             1/5            0/2            0/2            0/3
  v4          11/12     0.65 to 0.99             5/5            1/2            2/2            3/3
  paired, same 12 cases: fixed 10, broken 0, unchanged 2
  difference in pass rate: +0.83 (95% interval +0.58 to +1.00), sign test p = 0.0020
  held-out failures in v4: 1
    m02 [multi_clause] legal_correct: The answer lacks or changes 99.5 from the reference.
  release criteria:
    [x] regression gate passes on the dev split
    [x] judge kappa on its check half >= 0.80 (is 0.89)
    [x] no held-out case broken against the pilot build
    [x] improvement interval excludes zero
    [x] no invented answer on held-out unanswerable questions
  DECISION: SHIP lexa-v4 with 1 known issue logged
```

**The intervals.** `v4` passes 11 of 12, or 92%. With 12 cases, the 95% confidence interval runs from 0.65 to 0.99. The report uses the Wilson interval, a formula for pass rates that stays sensible near 0% and 100%, where a bootstrap on so few cases collapses to almost no width. The honest statement is "on questions like these, the true pass rate is probably between 65% and 99%", not "Lexa is 92% accurate".

**The paired comparison.** Both versions ran on the same 12 cases, so the comparison is paired: 10 cases fixed, none broken, 2 unchanged. The difference is +0.83 with a bootstrap interval of +0.58 to +1.00, and a sign test on the ten changed cases gives p = 0.002. Twelve cases cannot pin down the absolute pass rate, but they are enough to show that `v4` is better than `v1`, because the difference is very large and all in one direction. The same sample could not have separated `v4` from `v3`, which differ by one held-out case.

**The failure.** The one held-out failure, `m02`, asks what availability is promised and what happens if it is missed. The answer needs two clauses and retrieval returned one. The question says "availability"; the synonym list from step 5 maps "uptime" but nothing maps "availability" to the clause's "available". This is the suspicion from step 5 confirmed: recall of 1.00 on the dev split was partly a product of tuning the list on the dev questions. The held-out split did its job.

**Decision:** ship `v4`. All five criteria are met, and the criteria never required perfection. The release note lists one known issue (retrieval misses word-form variants; fix is stemming or embedding retrieval, next cycle), the judge's blind spot with the lawyer spot-check that covers it, and the cross-contract gap from step 8. The held-out set needs to grow: 12 cases gave an interval 34 points wide.

## The whole programme in one command

```
$ python3 -m ch16.run_all
```

runs steps 2 to 9 in order and prints every block of output shown above. It is about 800 lines of Python on top of `evalkit`, with no other dependencies.

## The one-page eval plan

By week 8 the team could describe its programme on one page. Here is the template with Lexa's entries. Copy the headings.

> **Eval plan: Lexa contract Q&A** (owner: engineering lead; reviewed monthly)
>
> **1. What quality means.** A lawyer can rely on the answer without opening the contract: it is legally correct, every quote is verbatim, every citation points to the clause it came from, and Lexa says so when the contract is silent.
>
> **2. Failure modes, in priority order.** (1) Invented answer on a silent contract. (2) Missed exception or condition. (3) Altered quote. (4) Wrong clause or wrong contract. (5) Citation to something not shown. (6) Clause lookup opens nothing or the wrong clause. (7) Format.
>
> **3. Datasets.** `dataset.jsonl` v0.1: 40 cases, 4 slices, 28 dev / 12 held out. Calibration set: 80 lawyer-labelled answers. Source of new cases: weekly review queue. Owner: one named engineer; a lawyer approves every reference answer.
>
> **4. Scorers.** Code: format, citation exists, quote in source, refusal, end state. Judge: legal correctness, rubric v2, kappa 0.89 on check half; known blind spot on partial exceptions. Retrieval: recall@3, wrong-contract share. Human: lawyer spot-check of multi-clause answers per release.
>
> **5. Gates.** On every merge: per-slice thresholds (unanswerable 1.00, single 0.90, multi 0.75, lookup 0.80), citation and quote checks at 1.00, no previously passing case broken. For release: the five criteria on the held-out split.
>
> **6. Online.** Code checks on all traffic; thumbs-down and edit rate; 30 answers a week to lawyer review. Alert if quote check falls below 98% or refusal rate doubles week on week.
>
> **7. Owners and cadence.** Gate thresholds: product manager with lawyers. Judge calibration: re-run on any change to the judge model or rubric, and at least quarterly. Dataset review: monthly. Taxonomy re-read with a lawyer: quarterly.
>
> **8. Costs.** See budget. Review when lawyer hours exceed 6 a week or eval spend exceeds 5% of model spend.
>
> **9. Not covered.** See "What was left out".

If you cannot fill in section 1 in two sentences, do that before anything else.

## A rough budget

These figures are the book's illustration for a team of this size. The proportions are the useful part.

| Step | Engineer hours | Lawyer hours |
|---|---|---|
| 1. Trace reading and taxonomy | 12 | 8 |
| 2. Dataset, 40 cases with references | 16 | 6 |
| 3. Code scorers and first fixes | 12 | 0 |
| 4. Guideline, 80 labels by two lawyers, adjudication, rubric | 20 | 12 |
| 5. Retrieval eval and fix | 10 | 0 |
| 6. Tool check and fix | 6 | 0 |
| 7. Suite, gate, CI wiring | 14 | 2 |
| 8. Online scoring, review queue, two weeks of review | 24 | 6 |
| 9. Release report and meeting | 6 | 2 |
| **Total** | **120** | **36** |

120 engineer hours over eight weeks is one engineer at a little under half time. At an assumed £150 an hour, the lawyers cost £5,400, and that is the largest cash cost in the programme by a wide margin. Model spend is small by comparison. A full run of the suite is 40 cases with a generation call and a judge call each, about 80 calls; if you assume 2p a call, a run costs £1.60, and thirty runs a day with no caching (Chapter 12) costs under £50 a day. Replace the assumed prices with your own. Expert time is the scarce resource, so spend it on what only experts can do (reading traces, writing references, labelling for calibration).

The ongoing cost after week 8 is about four engineer hours and three lawyer hours a week.

## What was deliberately left out

Lexa's programme left these out, on purpose and in writing:

- **Multi-turn conversations.** Pilot lawyers ask one question at a time. Follow-ups were under 10% of traces.
- **Cross-contract questions.** Found in step 8, added to the next dataset version, not gating this release.
- **Latency and cost per answer.** Logged, not gated.
- **Adversarial inputs,** such as a contract containing text that tries to instruct the model. Needed before Lexa reads documents from opposing parties.
- **Comparing models** (Chapter 14). The suite now makes this a one-day job. Not done before release, because changing two things at once makes neither result readable.
- **An A/B test** (Chapter 13). Three pilot firms is too little traffic.
- **Scanned or badly formatted contracts.** The corpus is clean text.

Each item has a reason and a condition for revisiting it. That is the difference between a scoping decision and a gap.

## Recognising eval debt

**Eval debt** is the growing gap between what your evals measure and what your product actually does. Like technical debt it accumulates quietly and shows up as wrong decisions. The signs:

- **The suite always passes.** `v4` scores 28 of 28 on the dev split. A suite at 100% can detect regressions but no longer guides improvement. Add harder cases.
- **Production surprises the dataset.** A failure reported by a user that no case would have caught is a coverage gap. A steady stream of them means the dataset describes an old product.
- **The judge has not been re-calibrated** since the model, the rubric or the kind of answers changed.
- **Thresholds nobody can explain,** or thresholds that were lowered to make a release pass.
- **Disabled or skipped cases** marked "flaky", with no owner and no date.
- **Fixes tuned on held-out data.** Once you have looked at why `m02` failed and written a fix for it, `m02` is no longer held out. Rotate fresh cases in.
- **The suite is too slow or costly to run on every change,** so people stop running it.
- **Nobody has read raw traces in a month.**
- **One person understands the evals.**

## Tool walkthrough: choosing your tools

This chapter has no new tool code. The question is which parts of the hand-written programme to keep writing by hand, and which a platform would take over.

Four tools appear across this book as options: Braintrust, Langfuse, LangSmith and MLflow. Their documentation, checked in November 2026, describes broadly the same capabilities: tracing of application runs, datasets, experiments that run a system over a dataset and score it, LLM judges and custom code scorers, human annotation, and some form of scoring or monitoring of production traffic. Langfuse and MLflow describe themselves as open source; LangSmith's documentation describes cloud, hybrid and self-hosted options. The claims here are deliberately general, because details change faster than a book. Pages checked: `https://docs.braintrust.dev/`, `https://langfuse.com/docs`, `https://docs.langchain.com/langsmith/evaluation`, `https://docs.langchain.com/langsmith/annotation-queues`, `https://mlflow.org/docs/latest/genai/eval-monitor/`. None of these tools was run for this chapter.

### What a platform takes over, and what stays yours

| Piece | In `code/ch16/` | A platform typically provides | Stays yours |
|---|---|---|---|
| Traces | The dict `Lexa.__call__` returns | Automatic capture and a viewer | What a trace must contain |
| Datasets | `dataset.jsonl` in Git | Versioning, an editing UI, turning a production trace into a case | The cases, slices and references |
| Runs | `run_eval`, `compare` | Parallel runs, caching, side-by-side diffs | Which comparison answers your question |
| Scorers | `scorers.py` | Somewhere to register and run them | The scorers |
| Judge | `judge.py` | Templates, running judges at scale | Rubric, calibration labels, agreement bar |
| Human review | A labels file | Annotation queues and reviewer tracking | Guideline, reviewers, adjudication |
| Gate | `gates.py` exit status | Results your CI can query | Thresholds, and who may change them |
| Online | Exercise 3 | Sampling rules, dashboards, alerts | Which signals mean quality |
| Statistics | `report.py` | Varies; check what is computed | Knowing which interval and test you need |

The right-hand column is the important one. A platform is plumbing and a user interface. The failure taxonomy, the dataset, the rubric, the labelling guideline and the release criteria are the content, and no vendor has them. With them, moving between tools is days of work. Without them, no tool helps.

### Build or buy

Build by hand, as this chapter did, while you are still discovering what to measure, when one engineer runs the evals, or when your data cannot leave your infrastructure and self-hosting a platform is more work than the harness.

Adopt a platform when the pain is plumbing: domain experts such as Lexa's lawyers need to review and label without touching JSON files, several people need to see each other's experiments, or production traces need to flow into datasets. The step that hurt most without a platform was step 8. Review queues and trace browsing are real products to build.

A common path is the one Lexa's team took after week 8: keep the dataset, scorers and gate in the repository, and adopt a platform for tracing and the review queue.

### Questions to ask a vendor

- **Export.** Can I get every dataset, score, trace and annotation out in bulk, in an open format? Try it during the trial.
- **Data.** Where are prompts and outputs stored, who can read them, and can I self-host? With client contracts, this is Lexa's first question.
- **Scorers and judges.** Can I run my own code scorers and my own judge prompt unchanged? Can I read the full prompt of any built-in judge and measure its agreement with my labels?
- **CI.** Can a pipeline start a run and fail on thresholds I define per slice?
- **Human review.** Can a domain expert who is not an engineer label comfortably, and can I see disagreement between reviewers?
- **Coupling.** Does it work with my stack as it is, or assume a particular framework?
- **Cost and statistics.** How is production scoring priced, can I control sampling, and does it show intervals or only point scores?

Run the trial on your own dataset and your hardest slice. A demo on the vendor's sample data tells you as much as Lexa's week-0 demo told the team.

## Common mistakes

- **Starting with a metric instead of with traces.** A "hallucination rate" would have missed altered quotes, the most common failure, because nobody yet knew it was one.
- **Building the judge first.** Lexa's code scorers took a day and found the first three fixes. The judge took two weeks and twelve lawyer hours.
- **Trusting an uncalibrated judge, or reporting only raw agreement.** Rubric v1 agreed with lawyers 62% of the time while catching 3 of 33 bad answers.
- **Scoring only end to end.** The contract filter looked like the obvious fix and did nothing for recall. Only a separate retrieval metric showed that.
- **Checking the answer when the feature is an action.** Case `l08` passed every answer-level check with an empty side panel.
- **One overall threshold.** `v3` scored 89% overall and 25% on the slice that mattered most.
- **Tuning on the held-out set,** or looking at it early. Its only value is that nothing has been fitted to it.
- **Quoting a pass rate without an interval.** 11 of 12 is "between 65% and 99%".
- **Stopping at release.** The cross-contract gap was only visible in production traffic.

## Summary

Lexa's eval programme took eight weeks, 120 engineer hours and 36 lawyer hours, in this order: read traces and name the failure modes; write a small tagged dataset with a held-out portion; turn every failure mode that code can check into a code scorer; build a judge only for what remains and calibrate it against expert labels; score retrieval separately; check actions on their end state; gate each slice in CI; score sampled production traffic and feed rejected answers back into the dataset; and decide the release against criteria written in advance, with intervals and a paired comparison.

Each step moved a number and drove a decision. Verbatim quotes went from 13 of 28 to 28 of 28. Invented answers went from 7 to 0, which exposed 4 wrong refusals, which pointed at retrieval, where recall@3 went from 0.76 to 1.00 on the dev split. The judge's kappa went from 0.11 to 0.90. The gate blocked a version that scored 89% overall. The held-out split then showed that one dev-set gain did not fully generalise, and the release went out with that written down.

Whatever tools you adopt, the taxonomy, dataset, rubric, guideline and release criteria are yours. Put them on one page, name an owner for each, and keep reading traces.

## Terms introduced

- **eval programme**: everything a team does on an ongoing schedule to know whether its AI product works, including datasets, scorers, human review, gates, online measurement and their owners.
- **eval plan**: a short written description of an eval programme stating what quality means for the product, the failure modes, datasets, scorers, gates, owners, review cadence and costs.
- **release criteria**: the conditions, agreed before results are seen, that a new version must meet in order to ship.
- **eval debt**: the accumulated gap between what a team's evals measure and what its product and users actually do.

## Interview questions

**1. You join a team with an LLM product in pilot and no evals. What do you do in your first two weeks?**
Read 50 to 100 real traces with a domain expert and group what goes wrong into a failure taxonomy. Build a few dozen tagged cases covering those failure modes, with some held out. Write code scorers for every failure mode code can detect, and get a baseline. No judge and no dashboard in those two weeks.

**2. How do you decide what gets a code scorer and what gets an LLM judge?**
Anything that can be stated as a deterministic rule gets code: format, whether a quote appears in its source, whether a citation is real, whether the system refused when it should. A judge is for what needs reading comprehension or domain judgement, such as whether an answer omitted a material exception. For Lexa that split was five code scorers to one judge.

**3. Your judge agrees with human labels 90% of the time. Is that good enough?**
The 90% alone does not say. If 90% of answers are good, a judge that always passes scores 90%, so I want kappa and the catch rate on human-rejected answers. I want to know how well the humans agree with each other, which is the ceiling. And I want the agreement measured on examples the rubric was not tuned on. Then I read the disagreements.

**4. Why set gates per slice instead of one overall threshold?**
An overall number averages over cases with different stakes. A version can score 89% overall and 25% on the slice where failures do most harm. Per-slice gates let the product's owners set a stricter bar where it matters. The cost is that small slices give coarse, noisy thresholds, so keep slices few and grow the important ones.

**5. A release candidate passes 11 of 12 held-out cases. What do you tell the product manager?**
The estimate is 92% with a 95% interval of roughly 65% to 99%, so do not quote it externally. The paired comparison with the current version on the same cases is more precise: how many fixed, how many broken, and whether the difference is clearly above zero. Then the one failure, read and explained, and that the held-out set must grow.

**6. What is eval debt and how would you spot it on a team you just joined?**
The gap between what the evals measure and what the product does now. Signs: a suite at 100% for months, user-reported failures no case covers, a judge not re-checked against human labels since the model changed, disabled flaky cases, thresholds nobody can justify, and nobody reading raw traces.

**7. A prompt fix raised one metric and lowered another. How do you reason about it?**
Check whether the failure moved instead of disappearing. Telling Lexa to refuse took invented answers from 7 to 0 and wrong refusals from 0 to 4, because refusal exposed retrieval misses. I would read the newly failing cases, score the stages separately to find the one responsible, and weigh the two failure types by their cost to users.

## Exercises

Solutions are in `code/ch16/solutions/`.

1. **Move judge work into code.** Write a code scorer `cites_expected` that fails when an answerable, non-refused answer does not cite every clause in `expected["clauses"]`. Run it on `v3` over the dev split next to `legal_correct`. Which `multi_clause` case does it catch that the judge misses, and what does that say about the blind spot from step 4? (`python3 -m ch16.solutions.ex1_cites_expected`)

2. **How much does a small slice prove?** Using `wilson` from `report.py`, print the 95% interval for `v4`'s pass rate on each dev slice. Then compute how many cases a slice needs before a perfect score has a lower bound of at least 0.80, 0.90 and 0.95. (`python3 -m ch16.solutions.ex2_slice_intervals`)

3. **A small online scorer.** Write ten questions that are not in the dataset, with no expected answers, to stand in for sampled production traffic. Run `v1` and `v4` on them using only scorers that do not read `case.expected`, and print which answers a review queue should receive. The solution's `v4` refuses 7 of its 10 questions. The scripted model is crude about unseen questions, so treat the figure as an illustration, but say what a refusal rate far higher online than offline would tell you about a real dataset. (`python3 -m ch16.solutions.ex3_online_sample`)

4. **Write an eval plan.** Fill in the one-page template for Helpline, the support agent that can look up orders and issue refunds. Name at least five failure modes, at least one of which is an action and not an answer. A sample is in `solutions/ex4_helpline_plan.md`.
