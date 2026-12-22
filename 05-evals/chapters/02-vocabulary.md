# Chapter 2: The vocabulary of evals, from zero

**What you will learn**

- The nouns every eval is made of: test case, dataset, input, expected output, scorer, score, metric, run and baseline, and how they connect.
- What tokens and system prompts are, to the depth the rest of this book needs.
- What a trace is and why you want one for every model call.
- The difference between offline and online evaluation, and where each fits.
- How to build each noun by hand in about a hundred lines of plain Python.
- What Braintrust, Langfuse and LangSmith call the same things.

Chapter 1 argued that an eval is a repeatable measurement: fixed inputs, the system under test (the exact model, prompt and code being measured) run on each, and a score for each output. This chapter names the parts. The vocabulary is small, about fifteen words, and most of them describe things you already use in testing under another name. Teams get into trouble when they use these words loosely, so this chapter defines each one against a single worked example and builds it in code.

## Case: Journa, the worked example

Journa is a clinical note-taker. A doctor's appointment is recorded and transcribed, and Journa turns the transcript into a structured record with three parts: the patient's symptoms, their medications and the plan. The doctor reads the record, corrects it if needed and signs it into the patient's file.

Here is one transcript and the record Journa should produce.

```text
Doctor: How has the diabetes been?
Patient: Fine, I'm still taking the metformin every morning. I do get tired in the afternoons.
Doctor: Your cholesterol is up, so I'm starting you on atorvastatin 20 mg at night.
        We'll repeat the blood test in three months.
```

```text
Symptoms: afternoon tiredness
Medications: metformin every morning (ongoing); atorvastatin 20 mg at night
Plan: repeat blood test in three months
```

The stakes are different from Helpline's in chapter 1. A missing medication in a medical record can lead the next doctor to prescribe something that interacts with it. The people who can say whether a record is right are clinicians, not engineers. Journa's clinical lead, a practising doctor, signs off on releases.

The situation in this chapter: the team is changing Journa's instructions because a doctor reported that records sometimes leave out medications the patient was already taking. Every term below is introduced as a step in checking whether that change helped.

The code is in `code/ch02/`. It deliberately uses no framework, only dataclasses, dicts and functions, so that you can see each noun is ordinary data. Chapter 3 turns the same shapes into a reusable harness.

## Two terms about models first: token and system prompt

Two words about how models work come up in every later chapter. You need a working understanding of each, not the theory.

### Token

A model does not read characters or words. It reads **tokens**: small pieces of text, each mapped to a number. A token is often a short word or a part of a longer one. "the" is typically one token; "atorvastatin" is typically split into several. As a rough guide for English, a token is three to four characters, so a 300-word transcript is in the region of 400 tokens. The exact split depends on the model, and each provider offers a way to count tokens exactly.

Tokens matter to you for three practical reasons.

- **Cost.** Providers charge per token, with separate prices for input tokens (what you send) and output tokens (what the model writes). An eval of 500 cases costs 500 times the tokens of one call, so token counts are how you estimate what an eval run will cost.
- **Limits.** Each model has a maximum number of tokens it can read in one call and a maximum it can write. If the output hits the maximum, it stops mid-sentence. A truncated record is a failure your eval should catch.
- **Speed.** Models produce output one token at a time, so a longer output takes longer.

In this book's code, every model call returns a `Reply` with `input_tokens` and `output_tokens`. The offline stand-in model estimates them as characters divided by four; a real model reports exact counts.

### System prompt

Chapter 1 defined the prompt as all the text sent to the model. In practice that text has two parts with different owners.

The **system prompt** is the part written by you, the developer. It holds the standing instructions: what role the model plays, what format to answer in, what rules to follow, what facts to use. It is the same for every request. The other part is the user's input for this particular request: here, one transcript.

```python
SYSTEM_V1 = """You are Journa, a clinical note-taker. Read the transcript of a doctor-patient
conversation and write a record with exactly three lines: Symptoms, Medications, Plan.
Under Medications, record what the doctor prescribes."""

reply = model.complete(transcript, system=SYSTEM_V1)
```

When someone says "we changed the prompt", they almost always mean the system prompt. It is the part of the system under test you will change most often, and so it is the thing your evals most often compare two versions of. Treat it like source code: keep it in version control and give versions names.

Read `SYSTEM_V1` again with the doctor's complaint in mind. It says to record "what the doctor prescribes". Metformin, in the transcript above, was not prescribed in this appointment; the patient was already taking it. The instruction is the likely cause of the complaint. The team writes a second version:

```python
SYSTEM_V2 = """... Under Medications, record every medication the patient is prescribed or is already taking."""
```

The question for the rest of the chapter is whether version 2 is better than version 1, and how you would know.

## Input, expected output and test case

An **input** is what you give the system under test for one example. For Journa it is one transcript. For Helpline it was one customer question. The input should be what the system receives in real use, in the same form: if production transcripts contain speech-recognition errors and interruptions, eval inputs should too.

An **expected output**, also called a **reference answer**, describes what a good output is for that input. It comes in different strengths:

- the complete ideal output (the full three-line record);
- the facts the output must contain (the medications that must be listed);
- a label (for a system that classifies appointments as urgent or routine, the word "urgent").

For this chapter the expected output is the list of medications that must appear, written by a clinician who read the transcript: `{"medications": ["metformin", "atorvastatin"]}`. That is narrower than a full reference record, and it is a choice: it is quick for a clinician to write and easy to check, and it ignores symptoms and plan entirely.

Not every eval has expected outputs. Some scoring methods judge an output on its own ("is this record free of invented facts?"). You will meet those from chapter 6 onwards. When you can write an expected output, do, because checking against a known answer is simpler and more reliable than judging without one.

A **test case**, or just **case**, is one example: an input, usually an expected output, and an identifier. In code it is a small record:

```python
@dataclass
class Case:
    """One test case: an input and what a good output should contain."""

    id: str
    input: str  # the transcript
    expected: dict  # the reference answer, here {"medications": [...]}
```

The identifier matters more than it looks. It is how you refer to a case in a discussion ("j3 is failing again"), and it is how two runs are lined up for comparison later.

A case is close to a unit test's fixture and assertion, with one difference: the expected output is not compared with `==`. Something has to decide whether the actual output is acceptable given the expected one. That something is the scorer, defined below.

## Dataset

A **dataset**, also called an **eval set**, is the collection of cases you evaluate on. The Journa dataset in this chapter has five cases, stored one JSON object per line in `code/ch02/data/journa_cases.jsonl`:

| Case | Appointment | Expected medications |
|---|---|---|
| j1 | Sore throat; antibiotic prescribed | amoxicillin |
| j2 | Knee pain; patient already on a blood-pressure drug | ibuprofen, lisinopril |
| j3 | Diabetes review; new cholesterol drug | metformin, atorvastatin |
| j4 | Headaches; patient says "Advil when it gets bad" | ibuprofen |
| j5 | Cough; doctor considers a codeine syrup and decides against it | salbutamol |

Five is far too few for a real decision. It is enough to see every noun in action and small enough to read in full. A real Journa dataset would hold a few hundred transcripts.

The word "dataset" may suggest the huge collections used to train models. An eval dataset is different in purpose and size. It is not used to teach the model anything. It is a fixed yardstick, and its value comes from staying the same between measurements so that results can be compared.

What goes into the dataset decides what the eval can tell you. Cases j2 and j3 are there because they contain a medication the patient was already taking, which is the reported problem. Cases j4 and j5 were added by the clinical lead for other reasons, which become clear below. Chapter 4 is about building datasets well.

## Task and output

To evaluate, you need a function that takes one case's input, runs the system under test and returns its output. This book calls that function the **task**. For Journa it sends the transcript to the model with the system prompt and returns what comes back:

```python
def write_note(transcript: str, system_prompt: str) -> Reply:
    """The system under test: a transcript in, a three-line record out."""
    return model.complete(transcript, system=system_prompt)
```

The task is the seam between your eval and your product. Ideally it calls the same code path production uses. If the eval calls the model one way and production calls it another, with a slightly different prompt or different settings, you are measuring a system your users never see.

The **output**, as in chapter 1, is what the system returns for one input. Under `SYSTEM_V1`, the output for case j3 is:

```text
Symptoms: afternoon tiredness
Medications: atorvastatin 20 mg at night
Plan: repeat blood test in three months
```

Metformin is missing. That is the reported problem, reproduced on a case you can re-run whenever you like.

## Scorer and score

A **scorer**, also called a **grader**, is a function that looks at one output, usually together with its case, and decides how good it is. A **score** is what it returns: a number, normally between 0 and 1, ideally with a reason.

```python
@dataclass
class Score:
    """One scorer's verdict on one output."""

    name: str
    value: float  # 1.0 = pass, 0.0 = fail
    reason: str = ""


def medications_listed(case: Case, output: str) -> Score:
    """A deliberately trivial scorer: is every expected drug name in the note?"""
    missing = [m for m in case.expected["medications"] if m.lower() not in output.lower()]
    if missing:
        return Score("medications_listed", 0.0, f"missing: {', '.join(missing)}")
    return Score("medications_listed", 1.0)
```

For case j3 under version 1, this returns `Score("medications_listed", 0.0, "missing: metformin")`.

Four things about scorers hold throughout the book.

**A scorer checks one property.** `medications_listed` says nothing about symptoms, doses or the plan. A real eval uses several scorers, each with its own name, and each produces its own score for every output.

**A score has a name and a reason.** The name says which property was checked. The reason says why the output failed, and it saves you from re-deriving that by hand when you read fifty failures.

**Scores are either pass/fail or graded.** A score of exactly 1.0 or 0.0 is a pass/fail verdict. A scorer can also return something in between, such as 0.5 for one of two medications found. Pass/fail is easier to reason about and to act on, and this book prefers it unless there is a clear reason for partial credit.

**A scorer can be wrong.** It is code (or, later, a model or a person) making a judgement, and its judgement has errors in both directions. The five Journa cases include one of each kind, shown below. The quality of your eval is limited by the quality of your scorers, and checking the scorers is part of the work.

Scorers come in three families, each with its own chapters: code that checks the output (chapter 5), a second model that judges it (chapter 6) and people who review it (chapter 7). `medications_listed` is the simplest kind of the first family.

## Metric and pass rate

A score describes one output. A **metric** is a number that summarises scores across the dataset. The most common metric is the **pass rate**: the share of cases whose score is a pass.

```python
def pass_rate(run_: dict) -> float:
    """The metric: the share of cases whose score is a pass."""
    scores = [r["score"].value for r in run_["results"]]
    return sum(scores) / len(scores)
```

With three of five cases passing, the pass rate is 0.60. When every score is 0 or 1, the pass rate is the same as the mean score, which is why harnesses often print "mean".

People mix up scorer, score and metric constantly, so it is worth fixing the three levels:

| Level | What it is | Journa example |
|---|---|---|
| Scorer | A function | `medications_listed` |
| Score | Its verdict on one output | 0.0 for case j3, "missing: metformin" |
| Metric | A summary over all cases | pass rate 0.60 |

Other metrics are built the same way: the mean of a graded score, the pass rate within one category of cases, the share of cases where every scorer passed, the average number of output tokens, the 95th-percentile response time. Cost and speed are metrics too, and a change that raises quality by two points while doubling cost needs both numbers on the table.

A metric throws information away by design. A pass rate of 0.60 does not say which cases failed or whether the failures matter. Always keep the per-case scores behind the metric and look at them.

## Run

A **run**, also called an **experiment**, is one execution of the whole thing: one version of the system under test, over one dataset, with one set of scorers, producing an output and scores for every case. In code it is a loop that collects results:

```python
def run(name: str, system_prompt: str, dataset: list[Case], scorer: Callable[[Case, str], Score]) -> dict:
    """One run: the task over every case, each output scored, a trace kept."""
    results = []
    for case in dataset:
        reply = write_note(case.input, system_prompt)  # the task
        score = scorer(case, reply.text)
        trace = {...}  # shown in the section on traces
        results.append({"case": case, "output": reply.text, "score": score, "trace": trace})
    return {"name": name, "results": results}
```

A run should have a name that says what was being tested (`journa-prompt-v1`) and should record enough to reproduce it: which system prompt, which model, which dataset version, when. A run is a snapshot. Once it is saved you do not edit it; you make another run.

The two words mean the same thing in this book. "Experiment" is what most hosted tools call it. "Run" is shorter and is what this book's code uses. One warning: some tools use "run" for something else, which the tool section at the end of this chapter covers.

Here is the first run, from `python -m ch02.anatomy`:

```text
Dataset: 5 cases

Run: journa-prompt-v1
  j1  pass  
  j2  pass  
  j3  FAIL  missing: metformin
  j4  FAIL  missing: ibuprofen
  j5  pass  
  pass rate: 0.60    tokens: 594 in, 185 out
```

## Baseline and comparison

A pass rate of 0.60 on its own is hard to interpret. It depends on how hard the cases are and how strict the scorer is. A score becomes useful when you compare it with another score on the same dataset and scorers.

The **baseline** is the run you compare against. Usually it is the current production version: the thing you would keep if the change turned out not to help. The new version being tested is often called the candidate. Here the baseline is the version 1 run, and the candidate is the same dataset and scorer with `SYSTEM_V2`:

```text
Run: journa-prompt-v2
  j1  pass  
  j2  pass  
  j3  pass  
  j4  FAIL  missing: ibuprofen
  j5  pass  
  pass rate: 0.80    tokens: 641 in, 194 out

Comparison against the baseline
  pass rate: 0.60 -> 0.80
  j3: fixed
```

A comparison has two layers, and you need both.

The metric layer: 0.60 to 0.80. Version 2 looks better.

The case layer: which cases changed. Here j3 was fixed and nothing regressed (a regression, from chapter 1, is a case that passed before and fails now). The case layer is what stops you from shipping a change that fixes three cases and breaks two, which the metric alone would report as an improvement.

The comparison is only valid because everything else was held constant: the same five cases, the same scorer, the same model. If you add cases or change the scorer between runs, the two pass rates are no longer measuring the same thing. When the dataset or scorers change, re-run the baseline.

The token counts moved as well: 594 to 641 input tokens, because the system prompt got longer, and 185 to 194 output tokens, because one record now lists one more drug. That is negligible here. It will not always be, which is why a comparison should show cost next to quality.

## What the scorer got wrong

Before trusting 0.80, read the outputs. Two cases repay it.

**Case j4 fails in both runs.** The patient said "Advil when it gets bad". Journa wrote "Advil as needed, maximum two tablets at a time". The clinician's expected output says "ibuprofen", the drug's generic name. The record is arguably correct; the scorer fails it because it compares strings and does not know that Advil is a brand of ibuprofen. Either the scorer needs to know about brand names, or the team decides that records must use generic names and this is a real failure. That is a decision for the clinical lead. Until it is made, the scorer is reporting a failure that may not be one.

**Case j5 passes in both runs, and it should not.** The doctor considered a codeine syrup and decided against it. Journa's record says "Medications: salbutamol inhaler; codeine cough syrup". The patient is now on record as taking an opioid they were never given. The scorer passes this because it checks only that expected drugs are present, not that no others are. This is the more dangerous kind of scorer error, because a passing case draws no attention.

So the honest reading of this small eval is: version 2 fixes the reported problem on the one case that shows it; one failure is a scoring question; and there is a serious error in case j5 that neither version fixes and the current scorer cannot see. The first exercise at the end of this chapter adds a second scorer that catches it.

A scorer is a measuring instrument, and instruments have errors. You find them the same way as here: by reading outputs next to scores, passes included.

## Trace

When a case fails, you need to see exactly what happened: what was sent to the model and what came back. A **trace** is the recorded detail of one execution of your system: every step it took, with each step's input, output, timing and token counts.

Journa in this chapter has one step, a single model call, so its trace is short. The `run` function stores one for every case:

```python
trace = {
    "case_id": case.id,
    "steps": [
        {
            "step": "model_call",
            "model": reply.model,
            "system_prompt": system_prompt,
            "prompt": case.input,
            "output": reply.text,
            "input_tokens": reply.input_tokens,
            "output_tokens": reply.output_tokens,
        }
    ],
}
```

Printed for case j3 in the baseline run (trimmed to one line per field):

```text
One trace (case j3, baseline run)
  step:          model_call
  model:         scripted
  system prompt: Under Medications, record what the doctor prescribes.
  prompt:        Patient: Fine, I'm still taking the metformin every morning. I do get tired in the afternoons.
  output:        Medications: atorvastatin 20 mg at night
  tokens:        119 in, 27 out
```

That trace contains the whole diagnosis: the patient mentions metformin, the instruction says to record what the doctor prescribes, and the output lists only the prescribed drug.

Real systems have more steps. A production Journa might first split a long transcript, then call the model once per section, then merge the results and validate the format. Its trace would show each of those steps, nested, with timings. When the final record is wrong, the trace tells you which step went wrong. The individual steps inside a trace are commonly called spans.

Traces serve evals in two ways. In an eval run, the trace of a failing case is how you debug it. In production, traces of real requests are the raw material for new cases: a doctor corrects a record, you find the trace, and the transcript and the corrected record become case j6. Record traces from the first day, even before you have evals, because you cannot go back and collect them afterwards.

One caution for Journa in particular: traces contain everything the system saw, and here that is patients' medical conversations. Who may read traces, how long they are kept and whether they may be copied into a dataset are questions to settle before you start collecting. Chapter 4 returns to this.

## Offline and online evaluation

Everything so far is **offline evaluation**: you run the system on a fixed dataset, on your own machine or in CI, before users see the change. You control the inputs, you usually have expected outputs, and nothing you do affects a real patient or customer.

**Online evaluation** measures the system on real usage, in production, as it happens or shortly after. The inputs are whatever users send. There are no expected outputs, because nobody wrote a reference record for an appointment that took place ten minutes ago.

| | Offline | Online |
|---|---|---|
| Inputs | A fixed dataset you chose | Real traffic |
| Expected outputs | Usually available | Not available |
| When | Before release | After release, continuously |
| Scoring | Any scorer, including ones that need a reference | Scorers that need no reference, plus user behaviour |
| Answers | "Is this change better than the baseline?" | "How is the system doing on real use right now?" |
| Main weakness | Only as good as the dataset | Finds problems after users have met them |

For Journa, online evaluation could mean running a no-reference scorer on a sample of each day's records (for example, checking that every record has all three sections), and tracking how often doctors edit the Medications line before signing. A doctor's edit is a strong signal that the record was wrong, and it costs nothing extra to collect.

The two feed each other. Offline evals let you make a change with some confidence. Online evaluation tells you whether your offline dataset still looks like reality, and supplies the failures that become new offline cases. A dataset written at launch and never updated slowly stops representing what users do.

Chapters 3 to 12 are mostly about offline evaluation, because that is where you start and where the fast development loop happens. Chapter 13 covers online evaluation in depth.

## Anatomy of an eval

All the nouns in one picture:

```text
                         DATASET (eval set)
            ┌──────────────────────────────────────────┐
            │ case j1: input + expected output         │
            │ case j2: input + expected output         │
            │ case j3: input + expected output   ...   │
            └───────────────────┬──────────────────────┘
                                │  for each case
                                ▼
   input ──────────►  TASK: runs the system under test   ──────►  TRACE
   (transcript)       (system prompt + model + code)              (every step: prompt,
                                │                                  output, tokens, timing)
                                ▼
                             OUTPUT
                        (the record written)
                                │
   expected output ──────►   SCORER(S)
   (medications)                │
                                ▼
                             SCORE            one per scorer, per case
                     (0.0, "missing: metformin")
                                │  collected over every case
                                ▼
                               RUN            name + all outputs, scores, traces
                         "journa-prompt-v2"
                                │  summarised
                                ▼
                             METRIC           pass rate 0.80
                                │  compared with
                                ▼
                            BASELINE          "journa-prompt-v1": pass rate 0.60
                                              case level: j3 fixed, 0 regressed
```

## Case: what the clinical lead needs from these nouns

The vocabulary is also a checklist for a conversation with the person who owns quality. For Journa that is the clinical lead, and each noun turns into a question only they can answer.

**What is one case?** One appointment transcript. The lead points out that appointments vary a great deal: a five-minute repeat prescription, a forty-minute first visit with a long history, a visit where a relative does most of the talking. The dataset needs each kind, so each case should carry a note of its type.

**What is the expected output?** The engineers assumed a full reference record. The lead says writing one takes about ten minutes per transcript, and that two doctors would phrase symptoms differently anyway. What they can write quickly and agree on is the list of medications with doses, and the list of follow-up actions. So the expected output becomes those two lists, and symptoms are left for a different scoring method later.

**What should a scorer check?** The lead ranks errors by harm: a medication that was never prescribed appearing in the record; a medication missing; a wrong dose; a missing follow-up. Formatting matters much less. That ranking becomes the list of scorers to build, in that order, and it puts the j5 problem (an extra medication) at the top, above the omission the team started with.

**Which metric?** The engineers proposed the pass rate of `medications_listed`. The lead's answer: the number that matters is the share of records with no medication error of any kind, because a doctor either can trust the Medications line or must re-check it against memory every time. On the five cases, with a second scorer for extra medications, version 2 produces a clean Medications line in three records out of five (j4 and j5 fail), which is a less comfortable number than 0.80 and a more honest one.

**What is the baseline?** The version doctors use today. The lead does not need to know whether version 2 is good in the abstract; they need to know whether it is safer than what is deployed.

**Offline or online?** Both. Offline on the dataset before any release. Online, the lead wants the edit rate on the Medications line per week, because that reflects real appointments.

The conversation takes an hour. It moves the team from "pass rate went from 0.60 to 0.80" to a plan that matches clinical risk. The vocabulary did not produce the answers, but it supplied the questions.

## Tool walkthrough: the same nouns in three tools

Hosted eval platforms are built from the same nouns, with different names. This table maps this chapter's vocabulary to the terms used in the documentation of Braintrust, Langfuse and LangSmith, checked in November 2026. No API code is shown here; chapter 3 walks through one tool's SDK. Nothing in this section was executed for this book: it is a reading of the three sets of documentation.

| This book | Braintrust | Langfuse | LangSmith |
|---|---|---|---|
| Test case | A record in a dataset (the docs also say "test case") | Dataset item | Example |
| Dataset | Dataset | Dataset | Dataset |
| Input | `input` | Input | Inputs (a dictionary) |
| Expected output | `expected` | Expected output | Reference outputs |
| Task | Task | Task | Target function (the docs also say "application") |
| Scorer | Scorer | Evaluator (the docs also say "evaluation method") | Evaluator |
| Score | Score | Score | Feedback |
| Run / experiment | Experiment | Experiment; one execution over a dataset is an "experiment run" | Experiment |
| Trace | Trace, made of spans | Trace, made of observations | Trace, made of runs |
| Offline evaluation | Experiments (the docs also say "offline evaluation") | Offline evaluation | Offline evaluation |
| Online evaluation | Online scoring | Online evaluation | Online evaluation |

Points worth knowing before you read any of these tools' documentation:

- **"Run" is the word to watch.** In this book a run is one execution of a whole eval. In LangSmith, a run is one step inside a trace, such as a single model call, and a trace is a collection of runs. What this book calls a run, LangSmith calls an experiment. Langfuse calls a step an observation and Braintrust calls it a span.
- **LangSmith calls scores "feedback".** The same word covers scores from automatic evaluators and ratings from people.
- **The dataset row has the same shape everywhere.** An input, an optional expected output, and metadata. Braintrust's dataset records also have a `tags` field; chapter 3 adds tags to this book's `Case` for the same purpose.
- **Each platform stores a trace per case in an experiment.** The trace this chapter built by hand as a dict is recorded automatically once the tool's tracing is set up, and the same trace viewer is used for eval runs and for production traffic.
- **Baseline is a setting, not a separate object.** Braintrust's documentation describes marking one experiment as the baseline that others are compared against. In any of the three, a baseline is simply an experiment you choose to compare with.

Sources: Braintrust, https://docs.braintrust.dev/evaluation-quickstart, https://docs.braintrust.dev/annotate/datasets, https://docs.braintrust.dev/observe/examine-traces and https://docs.braintrust.dev/evaluate/compare-experiments. Langfuse, https://langfuse.com/docs/evaluation/core-concepts and https://langfuse.com/docs/observability/data-model. LangSmith, https://docs.langchain.com/langsmith/evaluation-concepts, https://docs.langchain.com/langsmith/observability-concepts and https://docs.langchain.com/langsmith/evaluate-llm-application.

These three are examples. MLflow GenAI and other platforms have their own variants of the same table, and the mapping exercise takes ten minutes for any of them once you know the nouns.

## Common mistakes

- **Saying "the eval" for five different things.** "The eval is at 80%" may mean a scorer, a metric, a dataset or a run. Say which: "pass rate of `medications_listed` on the v3 dataset, run of 12 November".
- **Comparing runs that differ in more than one thing.** If the prompt, the model and the dataset all changed between two runs, the difference in the metric tells you nothing about any one of them. Change one thing, or re-run the baseline.
- **Reporting a metric without the baseline.** "92% pass rate" means little alone. "92%, up from 88% on the same dataset" is information.
- **Treating the scorer as ground truth.** Case j4 was failed for using a brand name; case j5 was passed with an invented medication. Read outputs against scores regularly, passing cases included.
- **Writing expected outputs alone as an engineer.** In a specialist domain, the engineer's idea of a correct output is a guess. The expected outputs and the ranking of errors must come from the domain expert.
- **Not recording traces.** Without the exact prompt and output for a failing case, you cannot tell whether the prompt, the input or the scorer was at fault.
- **Letting the eval task drift from production.** If the eval builds its own prompt instead of calling the production code path, it measures a system nobody uses.

## Summary

An eval is built from a short list of nouns. A test case pairs an input with an expected output. A dataset is the fixed collection of cases. The task runs the system under test on one input and returns an output. A scorer judges one output and returns a score with a name and a reason. A metric, most often the pass rate, summarises the scores. A run is one execution of all of that for one version of the system. A baseline is the run you compare with, and a comparison has a metric layer and a case layer.

Two model terms support the rest: a token is the unit models read, write and are billed in, and a system prompt is the developer-written part of the prompt that you will version and compare. A trace records what happened inside one execution, and is both a debugging aid and a source of new cases. Offline evaluation uses a fixed dataset before release; online evaluation scores real traffic after it.

On five Journa cases, a new system prompt moved the pass rate from 0.60 to 0.80 and fixed the reported omission. Reading the outputs showed that the scorer wrongly failed one case and wrongly passed another with a more serious error. Scorers are instruments with errors, and a metric is only as good as the cases and scorers under it.

## Terms introduced

- **test case**: one example to evaluate on, made of an identifier, an input and usually an expected output.
- **dataset (eval set)**: the fixed collection of test cases an eval is run on.
- **input**: what the system under test is given for one case.
- **expected output (reference answer)**: a description of what a good output is for a given input, ranging from a full ideal output to the facts it must contain.
- **scorer (grader)**: a function, model or person that judges one output, usually against its case, and returns a score.
- **score**: one scorer's verdict on one output, normally a number from 0 to 1 with a name and a reason.
- **metric**: a number that summarises scores, or other measurements such as cost, across a dataset.
- **pass rate**: the share of cases whose score is a pass.
- **baseline**: the run that a new run is compared against, usually the version currently in production.
- **run (experiment)**: one execution of one version of the system under test over a dataset with a set of scorers, with all outputs and scores recorded.
- **offline evaluation**: evaluating on a fixed dataset before release, away from real users.
- **online evaluation**: evaluating the system on real usage in production, without expected outputs.
- **token**: the unit of text a model reads and writes, roughly three to four characters of English, and the unit providers bill in.
- **system prompt**: the developer-written part of the prompt holding the standing instructions, the same for every request.
- **trace**: the recorded detail of one execution of the system, covering each step's input, output, timing and token counts.

## Interview questions

**1. Explain the difference between a scorer, a score and a metric.**
A scorer is the function (or model, or person) that judges one output. A score is its verdict on one output for one case, such as 0.0 with the reason "missing: metformin". A metric summarises scores across the dataset, such as a pass rate of 0.80. Keeping them apart matters because problems live at different levels: a bad metric may come from a bad system or from a faulty scorer, and you only find out by looking at individual scores.

**2. What makes a comparison between two eval runs valid?**
Both runs must use the same dataset and the same scorers, and ideally differ in exactly one thing, such as the system prompt. Then the difference in the metric can be attributed to that change. I would also compare at the case level, listing which cases were fixed and which regressed, because a net improvement can hide regressions. If the dataset or scorers have changed, the baseline has to be re-run.

**3. What is a baseline, and how do you choose it?**
It is the run a candidate is compared with. The usual choice is the version in production, because the decision is "ship this or keep what we have". For a new product, a simple first version or a cheaper model can serve. The baseline should be re-run whenever the dataset or scorers change, and periodically even when they do not, because a provider's model update changes the system under test.

**4. When would you use offline evaluation and when online?**
Offline for development and release decisions: it is fast, repeatable, safe, and allows reference-based scoring on cases I chose. Online for finding out how the system does on real traffic, which contains inputs my dataset lacks. Online evaluation has no expected outputs, so it relies on reference-free scorers and user signals such as edits. I would use both, and feed online failures back into the offline dataset.

**5. What is a trace and why does it matter for evals?**
A trace is the recorded detail of one execution: each step, its inputs and outputs, timings and token counts. For a failing eval case it shows what the model was sent and what it returned, which is how you tell a prompt problem from a data problem from a scorer problem. In production, traces are where new eval cases come from. In a multi-step system, the trace shows which step failed.

**6. Why do tokens matter when you plan an eval?**
Cost and time scale with tokens: providers bill per input and output token, and output is generated token by token. An eval's cost is roughly cases times tokens per case times price, multiplied again if each case runs several times or a model-based scorer is used. Token limits also create a failure mode, truncated outputs, that the eval should detect. I record token counts per run so cost can be compared alongside quality.

**7. A scorer gives a pass rate of 95%. What do you check before believing it?**
I read a sample of passing outputs and all the failing ones against their scores. I look for passes that should be failures, for example an output that contains the expected fact plus something false, and for failures that are really acceptable, such as a synonym. I check what property the scorer measures and what it ignores, whether the dataset covers the important kinds of input, and what the baseline scored on the same setup.

## Exercises

Solutions are in `code/ch02/solutions/`.

1. **A second scorer.** Write `no_extra_medications(case, output)`, which fails a record whose Medications line names a drug that is not in the expected list. You will need a list of drug names to look for; a short hand-written one is fine. Run both scorers on the version 2 outputs and print a pass rate for each. Which cases does the new scorer fail, and is each one a real error? (Solution: `ex1_second_scorer.py`.)
2. **A cost metric.** Using the token counts stored in the traces, compute the cost of each run with made-up prices of $3 per million input tokens and $15 per million output tokens. Print the cost per case, and the cost per day at 2,000 records a day. (Solution: `ex2_cost.py`.)
3. **Map the vocabulary onto another product.** For Kvartal, which answers questions over company earnings calls and financial filings, name each noun in the "Anatomy of an eval" diagram: what is the input, the expected output, a case, a plausible scorer, a metric, the baseline, a trace. (One possible answer: `ex3_kvartal_mapping.md`.)
4. **Break the comparison.** Change `main` in `anatomy.py` so that the candidate run uses only the first three cases, and look at the two pass rates. Write two sentences on why the comparison is now meaningless, then restore the code. There is no solution file; the point is to see it once.
