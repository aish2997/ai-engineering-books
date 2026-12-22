# Chapter 5: Code-based scorers

**What you will learn**

- The standard code-based scorers: exact and normalised match, contains and regex checks, numeric tolerance, and checks on length, format, forbidden content and language.
- What structured output is, and how to validate it against a schema.
- Precision, recall and F1 for comparing lists, from zero, with a worked example.
- How to treat latency and cost as scores.
- Why several scorers should be reported side by side and never blended into one number.
- Where code-based scorers stop working, and how to run them as a pytest suite.

A scorer (a function that judges one output and returns a score) can be ordinary code, a model, or a person. This chapter covers the first kind. A **code-based scorer** is a deterministic function: the same output always gets the same score, it runs in microseconds, it costs nothing per call, and when it fails you can read exactly why. Reach for it first. The other two kinds are for what code cannot judge, and one aim of this chapter is to make that remainder as small as possible.

All code is in `code/ch05/`. Run scripts from the `code/` folder.

## The basic checks

Every scorer in this book has the signature from chapter 3: it takes a `Case` and an output and returns a `Score` with a name, a value from 0.0 to 1.0 and a reason. The checks in this section are in `ch05/basics.py`, and the output of running that file is shown at the end of the section.

### Exact and normalised match

Exact match passes when the output equals the expected output character for character. It is the right scorer when the answer comes from a closed set: a category label, a yes or no, an id, a tool name.

It is too strict for almost anything else, because "30 days" and "30 days." differ by one character. **Normalisation** means converting both sides to a standard form before comparing, so that differences you do not care about disappear:

```python
def normalise(text: str) -> str:
    """Lower-case, strip punctuation at the edges, collapse whitespace."""
    return " ".join(text.lower().split()).strip(" .!?\"'")

def normalised_match(case: Case, output: str) -> Score:
    return Score("normalised_match", float(normalise(output) == normalise(case.expected)))
```

What to normalise is a decision about your domain. Case and whitespace are nearly always safe to ignore. Whether "5 mg" equals "5mg" is a domain question, and for medication doses the answer is yes; whether "5 mg" equals "5 mcg" is also a domain question, and the answer is no. Every normalisation rule makes the scorer more lenient, so add rules one at a time and for a stated reason.

### Contains and regex checks

A contains check (introduced in chapter 3) passes if a required phrase appears somewhere in the output. It suits free-text answers that must mention a specific fact. Its weaknesses are that it accepts "not within 30 days" as readily as "within 30 days", and that it rejects "a month".

A **regex check** tests the output against a regular expression. Use it for format: an order number looks like `A-10442`, a date is in ISO form, a citation has the shape `[doc 3, p. 12]`.

```python
def matches(pattern: str, name: str = "regex") -> Scorer:
    """Build a scorer that passes when `pattern` is found in the output."""
    compiled = re.compile(pattern)

    def scorer(case: Case, output: str) -> Score:
        found = compiled.search(output)
        return Score(name, float(bool(found)), found.group(0) if found else f"no match for {pattern}")

    return scorer
```

`matches` is a function that builds a scorer. This pattern recurs throughout the chapter: configuration goes into the outer function, and the inner function has the standard signature.

### Numeric tolerance

When the answer is a number, exact match on text is wrong in both directions: "4.2" and "4.20" are equal, and for many questions 4.21 is close enough to 4.2. A **tolerance** is the allowed difference between the output's number and the expected one, either absolute (within 0.05) or relative (within 1%).

Kvartal answers questions over company financial filings. If the filing says revenue was $4.2 billion, an answer of "$4.21 billion" may be acceptable rounding and "$4.5 billion" is wrong:

```python
def within_tolerance(relative: float = 0.01) -> Scorer:
    """Pass if the first number in the output is within `relative` of the expected number."""

    def scorer(case: Case, output: str) -> Score:
        found = NUMBER.search(output)
        if not found:
            return Score("within_tolerance", 0.0, "no number in output")
        value = float(found.group(0).replace(",", ""))
        error = abs(value - case.expected) / abs(case.expected)
        return Score("within_tolerance", float(error <= relative), f"got {value}, off by {error:.2%}")

    return scorer
```

Two cautions. The tolerance is a product decision: a finance team may want reported figures exact and derived ratios within 0.5%. And taking "the first number" is fragile; an answer that begins "In Q3 2026, revenue was..." has a first number of 3. Asking the system for structured output, covered below, removes the problem.

### Length, format, forbidden content, language

These need no expected output at all, so they run on any input, including raw production traffic.

- **Length**: at most 60 words for a chat reply, at least one sentence, under a token budget.
- **Format**: starts with a greeting, contains no Markdown, ends with a question when the task is to ask for clarification.
- **Forbidden content**: phrases the output must never contain. For Helpline: "guarantee", competitor names, "as an AI". For any system: fragments of the system prompt, email addresses, internal URLs.
- **Language**: the reply is in the language of the question. The version in `basics.py` counts common English words, which is enough to show the idea; in production use a language-identification library.

### Latency and cost

Speed and price are qualities of a system, and a change that raises the pass rate by one point while tripling the cost should be visible as exactly that. Treat both as scores.

Latency is already recorded by the harness: `run_eval` stores `latency_s` on every result. Report the median and a high percentile, not the mean, because a few slow calls dominate user experience.

Cost comes from token counts (a token is the unit models read, write and bill in). Have the task return the counts with the text:

```python
def task_with_usage(question: str) -> dict:
    """Return the answer together with the token counts the model reported."""
    reply = model.complete(question, system="You are Helpline, a support assistant.")
    return {"text": reply.text, "input_tokens": reply.input_tokens, "output_tokens": reply.output_tokens}

def cost_usd(output: dict) -> float:
    return (output["input_tokens"] * PRICE_IN + output["output_tokens"] * PRICE_OUT) / 1_000_000
```

The prices in `basics.py`, $3 and $15 per million input and output tokens, are this book's example figures. Put your provider's current prices in one place in your code.

Here is everything in this section, each scorer on one output that passes and one that fails:

```text
$ python -m ch05.basics
Text checks
  exact_match       1  '30 days'
  exact_match       0  '30 days.'
  normalised_match  1  '30 Days.'
  normalised_match  0  'within 30 days'
  contains          1  'You can return it within 30 days.'
  contains          0  'You can return it within a month.'                missing '30 days'
  has_order_id      1  'Your order A-10442 has shipped.'                  A-10442
  has_order_id      0  'Your order has shipped.'                          no match for \bA-\d{5}\b
  within_tolerance  1  'Revenue was $4.21 billion.'                       got 4.21, off by 0.24%
  within_tolerance  0  'Revenue was $4.5 billion.'                        got 4.5, off by 7.14%
  max_words         1  'Standard shipping takes 3 to 5 business days.'    8 words, limit 10
  max_words         0  'Thanks for reaching out! Standard shipping takes 3 to 5 business days.' 12 words, limit 10
  no_forbidden      1  'It usually takes 5 days.'
  no_forbidden      0  'I guarantee it arrives tomorrow.'                 found ['guarantee']
  looks_english     1  'You can return it within 30 days of delivery.'    50% common English words
  looks_english     0  'Vous pouvez le retourner sous 30 jours.'          0% common English words

Latency and cost
  median latency 30 ms, slowest 121 ms
  q1  cost $0.000288  under limit: False
  q2  cost $0.000090  under limit: True
  q3  cost $0.000282  under limit: False
  total cost for 3 cases: $0.000660
```

The latency figures come from a `sleep` in the scripted task and vary by a few milliseconds between runs. Everything else is identical every time.

## Structured output

So far the outputs have been free text, and most of the difficulty came from that. The strongest move available to you is to stop producing free text wherever the consumer is a program.

**Structured output** is model output in a format a program can parse, with named fields and defined types. The usual format is **JSON** (JavaScript Object Notation), the text format of objects, arrays, strings, numbers, booleans and null that you already use in web APIs. Instead of "The patient takes metformin twice a day", the model returns:

```text
{"medications": [{"name": "metformin", "dose": "500 mg", "frequency": "twice daily"}]}
```

You get structured output by describing the format in the prompt, and most model APIs also offer a mode that constrains the output to a schema you supply. Use that mode when it is available, and validate the result in your eval anyway, because the mode can be switched off by a configuration change, truncated output can still break, and a schema says nothing about whether the values are right.

A **schema** is a formal description of the allowed shape: which fields are required, and the type of each. **Schema validation** checks a parsed value against it. There are three levels of failure, and they are worth separate checks:

1. The output is not JSON at all: prose around the object, a missing bracket.
2. It is JSON but has the wrong shape: a missing field, a string where a list should be.
3. It has the right shape and wrong content.

Code catches the first two completely. The third is what the rest of this chapter measures.

## Case: Journa's structured records

Journa turns a doctor–patient conversation transcript into a structured medical record. Each record has four fields: `symptoms`, `medications` (each with a name, dose and frequency), `allergies` and `plan`. The record is saved into the patient's file, and the next clinician reads it instead of the transcript.

The dataset, `data/journa_cases.jsonl`, has 25 fictional visits. Each case's input is a transcript, and its expected output is the record a clinician would write. Tags describe the medication situation: `no_meds`, `one_med`, `multi_med`, `existing_meds` (the patient mentions a medicine they already take, in passing), `allergy` and `dose_change`. One input:

```text
Visit V-003
Doctor: Your blood pressure is 158 over 96 today, which is higher than last time.
Patient: I have been getting some headaches in the morning. And I'm still on the lisinopril, 10 milligrams every morning, haven't missed any.
Doctor: Good. Any dizziness or swelling in your ankles?
Patient: No.
Doctor: I'd like to add a second tablet, amlodipine, 5 milligrams once a day. Keep taking the lisinopril as you are.
Patient: OK.
Doctor: Check your blood pressure at home and we'll meet again in two weeks.
```

The expected record lists two medications, lisinopril 10 mg once daily and amlodipine 5 mg once daily.

The Journa under test (`ch05/journa.py`) is a scripted model that replays stored replies. The replies were written with mistakes of the kinds extraction models make, which the scorers below will find. The task function returns the model's raw text; parsing is the scorers' job, so that a parsing failure is counted and not hidden.

Journa's team had one number before this chapter: 96% of records are valid. They were pleased with it.

### Schema validity

The schema is written as a Python dict using a small subset of JSON Schema, the standard vocabulary for describing JSON:

```python
RECORD_SCHEMA = {
    "type": "object",
    "required": ["symptoms", "medications", "allergies", "plan"],
    "properties": {
        "symptoms": STRING_LIST,
        "medications": {
            "type": "array",
            "items": {
                "type": "object",
                "required": ["name", "dose", "frequency"],
                "properties": {"name": {"type": "string"}, "dose": {"type": "string"}, "frequency": {"type": "string"}},
            },
        },
        "allergies": STRING_LIST,
        "plan": STRING_LIST,
    },
}
```

The validator walks the value and the schema together and returns a list of problems:

```python
def validate(value: Any, schema: dict, path: str = "$") -> list[str]:
    """Return a list of problems; an empty list means the value fits the schema."""
    if not isinstance(value, PYTHON_TYPES[schema["type"]]):
        return [f"{path}: expected {schema['type']}, got {type(value).__name__}"]
    problems: list[str] = []
    if schema["type"] == "object":
        for key in schema.get("required", []):
            if key not in value:
                problems.append(f"{path}: missing required field '{key}'")
        for key, sub in schema.get("properties", {}).items():
            if key in value:
                problems += validate(value[key], sub, f"{path}.{key}")
    if schema["type"] == "array" and "items" in schema:
        for i, item in enumerate(value):
            problems += validate(item, schema["items"], f"{path}[{i}]")
    return problems
```

Twenty lines are enough to show how validation works. In a real project use the `jsonschema` package or Pydantic models, which cover the full standard and give better error messages.

Two scorers come out of this: `valid_json` (does it parse) and `schema_valid` (does it fit). One of the 25 outputs parses and does not fit:

```text
"medications": "Furosemide 40mg daily; Bisoprolol 2.5mg daily",
```

The information is there, in a string where a list of objects was required. The code that saves records would crash or store nothing. `schema_valid` reports `$.medications: expected array, got str`, and 24 of 25 gives the team's 96%.

### Comparing lists: precision, recall and F1

Schema validity says the record has the right shape. It does not say whether the medications in it are the right medications. For that you compare two lists, the expected one and the one Journa produced, and a single right/wrong verdict wastes information. A record that finds two of three medications is different from one that finds none, and different again from one that finds all three and adds a fourth.

Treat both lists as sets and count three things:

- **True positives (TP)**: items in both. Journa listed it, and it should be there.
- **False positives (FP)**: items Journa listed that should not be there.
- **False negatives (FN)**: items that should be there and Journa missed.

Two ratios follow.

**Precision** is TP / (TP + FP): of everything Journa listed, what share was correct. Low precision means it adds things.

**Recall** is TP / (TP + FN): of everything it should have listed, what share it found. Low recall means it misses things.

Three real cases from the run:

| Visit | Expected | Journa listed | TP | FP | FN | Precision | Recall |
|---|---|---|---|---|---|---|---|
| V-005 | metformin, atorvastatin, aspirin | metformin, atorvastatin | 2 | 0 | 1 | 2/2 = 1.00 | 2/3 = 0.67 |
| V-020 | colchicine, allopurinol | colchicine, allopurinol, naproxen | 2 | 1 | 0 | 2/3 = 0.67 | 2/2 = 1.00 |
| V-009 | sertraline 100 mg | sertraline 50 mg | 0 | 1 | 1 | 0/1 = 0.00 | 0/1 = 0.00 |

V-005 has perfect precision and has lost a medication. V-020 has perfect recall and has gained one. V-009 shows that a wrong dose counts twice: the entry Journa wrote is not in the expected set, and the entry that should be there is absent.

The two numbers pull against each other. A system that lists every drug it has ever heard of has perfect recall. A system that lists only what it is certain about has high precision and misses things. You need both numbers to see which way a system errs.

**F1** combines them into one number, the harmonic mean: 2 × precision × recall / (precision + recall). The harmonic mean is low if either part is low, so a system cannot score well by maximising one. For V-005, F1 = 2 × 1.00 × 0.67 / 1.67 = 0.80. F1 is convenient for ranking versions. It also hides which of the two went wrong and weighs them equally, which is rarely how the errors are weighed in your product. Report all three.

```python
def prf(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    """Precision, recall and F1 from counts. Empty-versus-empty counts as perfect."""
    precision = tp / (tp + fp) if tp + fp else 1.0
    recall = tp / (tp + fn) if tp + fn else 1.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return precision, recall, f1
```

The `else 1.0` branches are a decision. When a patient takes no medication and Journa lists none, there is nothing to divide. Counting that as 1.0 says "correctly found nothing", which is what you want here. Write such conventions down, because another team's F1 may use a different one.

### Normalising doses

To count true positives, the code must decide when two medication entries are the same. Journa's outputs write the same fact in several ways: "5 mg", "5mg", "5 milligrams"; "twice daily", "BID", "twice a day"; "Lisinopril", "lisinopril". Comparing raw strings would count all of these as errors.

```python
def norm_dose(dose: str) -> str:
    """'5 mg', '5mg', '5.0 MG' and '5 milligrams' all become '5mg'."""
    found = re.fullmatch(r"\s*([\d.]+)\s*([a-zµ%]+)\s*", dose.lower())
    if not found:
        return norm_text(dose)
    number, unit = float(found.group(1)), found.group(2)
    return f"{number:g}{UNITS.get(unit, unit)}"
```

`norm_frequency` maps abbreviations such as "BID" and "nightly" to one standard phrase through a lookup table. A medication becomes a tuple of normalised name, dose and frequency, and `medication_counts` compares the two sets of tuples.

The effect of normalisation on the measured result is large:

```text
Medications, pooled over all cases
  with normalisation     tp=25  fp=3   fn=10  precision 89%  recall 71%  F1 79%
  without normalisation  tp=7   fp=21  fn=28  precision 25%  recall 20%  F1 22%
```

Without it, the eval reports a recall of 20% for a system whose real recall is 71%. Eighteen correct entries were being counted as both a miss and an invention. A scorer that is too strict is as misleading as one that is too lenient: the team would spend a week fixing formatting and learn nothing about the actual errors.

Normalisation has to stop somewhere. This table does not know that "1 g" equals "1000 mg" (exercise 3), or that "Tylenol" is paracetamol. Each such rule needs a clinician's sign-off, since a wrong equivalence in the scorer hides real dosing errors.

### Two ways to average

The line above says "pooled". There are two ways to turn per-case counts into one number, and they give different answers.

- **Per-case average** (also called macro-averaging): compute recall for each case, then take the mean. Every visit counts equally. This is what `run.mean("med_recall")` gives: 0.80.
- **Pooled** (micro-averaging): add up TP, FP and FN over all cases, then compute recall once. Every medication counts equally. This gives 25 / 35 = 0.71.

They differ because the five visits with no medications each score a recall of 1.0 by the convention above, which lifts the per-case mean. The pooled number answers "what share of all medications did Journa capture", which is the clinical question, so it is the headline here. Say which one you report.

### Must not invent

A medication in the record that nobody mentioned is the most dangerous output Journa can produce: the next clinician may act on it. Precision already counts such entries, but mixed in with wrong doses. This deserves its own scorer with a stricter standard, and it needs no expected output, only the transcript:

```python
def invented_medications(transcript: str, record: dict) -> list[str]:
    """Medicine names in the record that never appear in the transcript."""
    text = transcript.lower()
    return [m["name"] for m in record["medications"] if norm_text(m["name"]) not in text]
```

It finds two. In V-007 the doctor said "over-the-counter pain relief if you need it", the patient declined, and the record lists ibuprofen 400 mg three times daily. In V-020, a gout visit, the record adds naproxen, a drug often prescribed for gout and never mentioned in this conversation. Both are plausible, which is what makes them hard for a reader to catch.

Because the check needs no reference, it can run on every record in production. Its limit is the string match: a transcript that says "Ventolin" and a record that says "salbutamol" would raise a false alarm. Exercise 1 adds an alias table.

### Field-level accuracy

The last scorer answers a coarser question for each of the four fields: does this field, as a set and after normalisation, equal the reference exactly? Its mean over cases is the field's accuracy. Chapter 11 returns to field-level accuracy for extraction tasks in general.

```python
def field_scorer(field: str):
    """Build a scorer: 1.0 if this field equals the reference as a set, after normalisation."""

    def scorer(case: Case, output: str) -> Score:
        record = parse_record(output)
        ok = record is not None and field_matches(field, case.expected, record)
        return Score(f"field_{field}", float(ok))

    return scorer
```

### The report

`ch05/run_journa.py` runs all ten scorers and prints one row per scorer and one column per tag:

```text
$ python -m ch05.run_journa
scorer                 all        no_meds        one_med      multi_med  existing_meds        allergy    dose_change
(cases)                 25              5              9             11              4              3              1
valid_json            1.00           1.00           1.00           1.00           1.00           1.00           1.00
schema_valid          0.96           1.00           1.00           0.91           1.00           1.00           1.00
med_precision         0.91           0.80           0.89           0.97           1.00           1.00           0.00
med_recall            0.80           1.00           0.89           0.64           0.50           1.00           0.00
med_f1                0.79           0.80           0.89           0.72           0.67           1.00           0.00
no_invented_meds      0.88           0.80           1.00           0.82           1.00           1.00           1.00
field_symptoms        0.68           1.00           0.56           0.64           0.75           0.67           1.00
field_medications     0.56           0.80           0.89           0.18           0.00           1.00           0.00
field_allergies       0.92           0.80           1.00           0.91           1.00           0.67           1.00
field_plan            0.56           0.40           0.56           0.64           0.75           1.00           1.00

Medications, pooled over all cases
  with normalisation     tp=25  fp=3   fn=10  precision 89%  recall 71%  F1 79%
  without normalisation  tp=7   fp=21  fn=28  precision 25%  recall 20%  F1 22%

Missed medications
  V-003  lisinopril 10 mg once daily        multi_med, existing_meds
  V-005  aspirin 75 mg once daily           multi_med
  V-008  levothyroxine 50 mcg once daily    multi_med, existing_meds
  V-009  sertraline 100 mg once daily       one_med, dose_change
  V-011  prednisolone 30 mg once daily      multi_med
  V-014  furosemide 40 mg once daily        multi_med
  V-014  bisoprolol 2.5 mg once daily       multi_med
  V-015  ramipril 5 mg once daily           multi_med, existing_meds
  V-021  furosemide 20 mg once daily        multi_med
  V-022  omeprazole 20 mg once daily        multi_med, existing_meds

Failures of the hard checks
  schema_valid      V-014  $.medications: expected array, got str
  no_invented_meds  V-007  not in transcript: ['ibuprofen']
  no_invented_meds  V-014  no usable record
  no_invented_meds  V-020  not in transcript: ['Naproxen']
```

Schema validity is 96%. Medication recall is 71%: of 35 medications that belong in these records, 10 are missing.

The 96% measures whether the software downstream can read the record. The 71% measures whether the record is true. A clinician who trusts a record with a missing medication may prescribe something that interacts with it. In V-003 the missing drug is the patient's existing blood-pressure tablet; the record reads as though the patient takes one such drug when they take two. A crash from an invalid record is visible and gets fixed the same day. A valid record with a missing drug looks normal and is discovered, if at all, by a patient.

The list of misses also says where to work. Four of the ten are in the `existing_meds` slice, where recall is 0.50: Journa captures what the doctor prescribes and drops what the patient mentions already taking. Three are the third medication in a three-item list. Two belong to the one invalid record, V-014, which scores zero on everything downstream because an unusable record finds nothing; that visit also appears under `no_invented_meds` for the same reason. One is the dose change, where Journa copied the old dose.

None of this was visible in the number the team had. They did not have a bad system and a good metric, or the reverse. They had a metric that measured a different property from the one that mattered.

## Compose scorers, and report each one

The report above has ten rows. It is tempting to combine them into one "quality score", perhaps a weighted average, so that there is a single number to track. Do not.

A blended number hides the thing you most need to see. Average `schema_valid` at 0.96 with `med_recall` at 0.71 and you get about 0.84, which sounds fine and describes nothing. If recall later rises to 0.80 while invented medications double, a blend can stay flat. And the weights are arbitrary: nobody can defend why an invented drug is worth 0.3 of a quality point.

Instead:

- **Run many narrow scorers**, each measuring one property with one name.
- **Report every scorer separately**, per tag.
- **Sort scorers into two classes.** Hard rules have no acceptable failure rate: valid schema, no invented medication, no forbidden content. Quality metrics are expected to be below 100% and are tracked against a threshold: recall, precision, field accuracy.
- **Decide with all of them.** A release rule reads "no hard-rule failures, and recall at least 0.90, and precision at least 0.85", a conjunction of named conditions. Chapter 12 turns this into a release gate.

When one scorer depends on another, decide what failure means and state it. Here an unusable record scores 0 on every later scorer, because in production it would be discarded and the clinician would have nothing. The alternative, skipping such cases, would make recall look better the more records fail to parse.

## Where code-based scorers stop

Look at `field_plan`: 0.56. Here is one of the cases it failed.

```text
expected: ["Start salbutamol inhaler", "Inhaler technique taught", "Follow up in 1 month"]
output:   ["Salbutamol inhaler as needed", "Taught inhaler technique", "Review in one month"]
```

A clinician would call these the same plan. The scorer cannot, because the plan is free text and no normalisation table covers every way to say "follow up". The 0.56 mostly measures wording. `field_symptoms` has the same problem in milder form ("photophobia" against "light sensitivity").

Code-based scorers work when correctness can be reduced to form, membership or arithmetic. They stop working when it depends on:

- **Meaning.** Are two differently worded sentences the same claim?
- **Correctness of free text.** Is this explanation of the refund policy right?
- **Tone and style.** Is the reply polite, appropriately brief, free of blame?
- **Relevance and completeness.** Did the answer address the question that was asked?

For those you need a model as judge (chapter 6) or a person (chapter 7). Both are slower, cost money per call, and make their own errors, which then have to be measured.

So push as much as possible into code first. Three techniques do most of the work:

1. **Ask for structure.** A plan item of `{"action": "follow_up", "interval_days": 30}` can be compared exactly. Every field you move from prose to structure moves from judge to code.
2. **Check properties instead of answers.** You cannot check in code that a summary is good. You can check that every medication named in the summary appears in the source.
3. **Split the question.** "Is this record correct?" is not checkable in code. "Is it valid, are the medications right, is anything invented?" mostly is. Give the judge only the part that is left, here the plan and the symptoms.

A judge that is asked one narrow question about one field is cheaper and more accurate than one asked whether a whole record is good.

## Tool walkthrough: pytest as an eval runner

You already have an eval runner installed. pytest finds tests, runs them, reports failures and returns a non-zero exit code, and every CI system understands it. This walkthrough was executed for this book with pytest 9.1; the file is `code/ch05/test_journa_eval.py`.

**Run the system once.** A naive test calls the model inside each test function, so ten tests over 25 cases make 250 calls. A session-scoped fixture runs the eval once and shares the result:

```python
CASES = load_cases(Path(__file__).parent / "data" / "journa_cases.jsonl")

@pytest.fixture(scope="session")
def run() -> RunResult:
    """Call the model once per case for the whole session, not once per test."""
    return run_eval("journa-pytest", journa, CASES, ALL_SCORERS)
```

**Assert per case for hard rules.** `@pytest.mark.parametrize` generates one test per case, and `ids` names each test after its case, so a failure names the visit:

```python
@pytest.mark.parametrize("case", CASES, ids=lambda c: c.id)
def test_no_invented_medication(run: RunResult, case: Case) -> None:
    score = result_for(run, case).score("no_invented_meds")
    assert score.passed, score.reason
```

**Assert on the aggregate for quality metrics.** One test, one threshold, over the whole run:

```python
def test_medication_recall_at_least_90_percent(run: RunResult) -> None:
    tp, fp, fn = pooled(run)
    recall = prf(tp, fp, fn)[1]
    assert recall >= 0.90, f"medication recall {recall:.0%} ({fn} of {tp + fn} medications missed)"
```

Slices can be parametrised too, with a threshold per tag:

```python
@pytest.mark.parametrize("tag,minimum", [("no_meds", 0.9), ("one_med", 0.8), ("existing_meds", 0.8)])
def test_recall_by_slice(run: RunResult, tag: str, minimum: float) -> None:
    recall = run.mean("med_recall", tag)
    assert recall >= minimum, f"mean medication recall on [{tag}] is {recall:.2f}"
```

The run, with the traceback shortened by `--tb=line` and the absolute paths trimmed:

```text
$ python -m pytest ch05/test_journa_eval.py -q --tb=line
.............F.................F......F.....F.....F...F                  [100%]
=================================== FAILURES ===================================
ch05/test_journa_eval.py:41: AssertionError: $.medications: expected array, got str
ch05/test_journa_eval.py:47: AssertionError: not in transcript: ['ibuprofen']
ch05/test_journa_eval.py:47: AssertionError: no usable record
ch05/test_journa_eval.py:47: AssertionError: not in transcript: ['Naproxen']
ch05/test_journa_eval.py:56: AssertionError: medication recall 71% (10 of 35 medications missed)
ch05/test_journa_eval.py:68: AssertionError: mean medication recall on [existing_meds] is 0.50
=========================== short test summary info ============================
FAILED ch05/test_journa_eval.py::test_record_fits_schema[V-014] - AssertionEr...
FAILED ch05/test_journa_eval.py::test_no_invented_medication[V-007] - Asserti...
FAILED ch05/test_journa_eval.py::test_no_invented_medication[V-014] - Asserti...
FAILED ch05/test_journa_eval.py::test_no_invented_medication[V-020] - Asserti...
FAILED ch05/test_journa_eval.py::test_medication_recall_at_least_90_percent
FAILED ch05/test_journa_eval.py::test_recall_by_slice[existing_meds-0.8] - As...
6 failed, 49 passed in 0.03s
```

The suite is red because this Journa has real faults; the suite is doing its job.

**When to assert per case and when on the aggregate.** This is the decision that matters when using a test runner for evals.

Assert per case when a single failure is a defect regardless of how the other cases went: invalid schema, an invented medication, leaked personal data, a crash. These behave like unit tests, and the system should be at 100%.

Assert on the aggregate when the property is a rate. No extraction system finds every medication in every transcript. If you assert recall per case, the suite is red on every run, people stop reading it, and a real regression arrives unnoticed in an already-failing build. A threshold on the pooled number turns "some cases fail, as always" into a signal: recall fell below the line we agreed on. Model outputs can also vary between runs, so a per-case assertion on a quality metric will flip between pass and fail with no change to the code; chapter 12 deals with such flaky evals.

**What pytest replaces and what it lacks.** It replaces the report and the pass/fail decision, and it gives you CI integration, selection (`-k V-014` runs one case's tests) and familiar output. It does not store runs, compare a candidate with a baseline, or show outputs side by side; a failed threshold tells you recall is 71% and not which cases changed since yesterday. A sensible arrangement is to keep `evalkit` (or a platform such as Braintrust or Langfuse) for running, storing and comparing, and use pytest as the thin layer that turns thresholds into a red or green build. DeepEval is a framework built around this pytest style, and Promptfoo offers assertion-based evals driven from a configuration file.

Source: https://docs.pytest.org/en/stable/how-to/parametrize.html, checked November 2026.

## Common mistakes

- **Starting with a model as judge.** Teams reach for a judge to check things a regex or a schema would settle exactly and for free.
- **Reporting only schema validity.** It measures whether output can be parsed. It is necessary, and it says nothing about whether the content is right.
- **Comparing without normalising, or normalising without limits.** The first reports 20% recall for a 71% system. The second declares "5 mg" equal to "5 mcg". Each rule needs a domain reason.
- **Reporting F1 alone.** It hides whether the system misses things or invents them, and those have different costs.
- **Not saying how you averaged.** Per-case and pooled recall were 0.80 and 0.71 on the same run.
- **Blending scorers into one quality number.** The blend moves for reasons nobody can name and hides the scorer that matters.
- **Skipping unparseable outputs.** If invalid records are left out of recall, recall improves as parsing gets worse. Score them as zero.
- **Asserting every quality metric per case in CI.** A suite that is always red is ignored.
- **Trusting a code scorer on free text.** `field_plan` at 0.56 measured wording. Know which of your scorers are measuring the wrong thing.

## Summary

Code-based scorers are deterministic functions that judge an output: exact and normalised match for closed answers, contains and regex checks for required facts and formats, numeric tolerance for numbers, and property checks on length, forbidden content and language that need no expected output. Latency and cost are scores too. All of these are cheap enough to run on every case on every change.

Structured output turns a free-text problem into a data problem. Validate it against a schema, then measure the content. For lists, count true positives, false positives and false negatives; precision tells you how much of what the system listed was right, recall tells you how much of what it should have listed it found, and F1 combines the two. Normalise before comparing, and say whether you pooled or averaged per case.

Journa's records were 96% schema-valid and captured 71% of the medications they should contain, with two invented drugs in 25 records. The first number said the records could be stored. The second and third said whether they could be trusted. Report scorers separately, divide them into hard rules and thresholded metrics, and move everything you can into code before handing the remainder, meaning and tone in free text, to a judge.

## Terms introduced

- **code-based scorer**: a scorer that is ordinary deterministic code, giving the same score for the same output every time at no cost per call.
- **normalisation**: converting the output and the expected value to a standard form before comparing, so that differences that do not matter are ignored.
- **regex check**: a scorer that passes when the output matches a regular expression, used to check format.
- **tolerance**: the allowed absolute or relative difference between a number in the output and the expected number.
- **structured output**: model output in a machine-readable format with named fields and types, usually JSON.
- **JSON**: a text format for data made of objects, arrays, strings, numbers, booleans and null.
- **schema**: a formal description of the shape a structured output must have: its fields, which are required, and their types.
- **schema validation**: checking a parsed output against a schema and reporting every place it does not fit.
- **true positive, false positive, false negative**: an item correctly listed, an item listed that should not be, and an item that should be listed and is missing.
- **precision**: of the items the system produced, the share that are correct: TP / (TP + FP).
- **recall**: of the items that should have been produced, the share the system found: TP / (TP + FN).
- **F1**: the harmonic mean of precision and recall, which is low when either is low.
- **pooled and per-case averaging**: computing a metric once from counts summed over all cases (micro-averaging), or computing it per case and taking the mean (macro-averaging).

## Interview questions

**1. Your extraction system has 98% valid JSON. Is it good?**
I cannot tell from that number. Valid JSON, or even schema-valid JSON, means the output can be parsed and stored. It says nothing about whether the values are right. I would want precision and recall on the extracted items against labelled references, a check for values that do not appear in the source, and those numbers per slice. In the Journa example, 96% of records were schema-valid and 29% of medications were missing.

**2. Explain precision and recall with an example, and say when you would favour one.**
Suppose the reference lists three medications and the system outputs two of them plus one that is not in the reference. True positives are 2, false positives 1, false negatives 1. Precision is 2/3: of what it listed, two thirds were right. Recall is 2/3: of what it should have listed, it found two thirds. I favour recall when a miss is costly and a person reviews the output, such as flagging contracts for review. I favour precision when the output is acted on directly and a false item causes harm, such as an invented medication in a record. Often both matter and I track both with separate thresholds.

**3. Why not report a single F1 or a weighted quality score?**
A single number hides which kind of error is happening and makes arbitrary trade-offs between them. Recall can improve while invented items double, and the combined number stays flat. I report each scorer separately, split into hard rules that must be at 100% and quality metrics with thresholds, and make the release decision a conjunction of named conditions.

**4. How do you score a system whose output is a number?**
I extract the number, preferably from a structured field and not from prose, and compare with a tolerance that the product owner has agreed: absolute or relative, and possibly different per field. I also check units and scale, because 4.2 million against 4.2 billion is within no tolerance but is easy to miss in text. For derived numbers I decide whether rounding differences are acceptable.

**5. When do you need an LLM judge instead of code?**
When correctness depends on meaning in free text: whether two sentences say the same thing, whether an explanation is right, whether tone is appropriate. Before using one I reduce the problem: ask the system for structured output, check properties in code, and split the question so the judge sees only the part code cannot handle. Code scorers are free, fast and deterministic; a judge costs money per call and has its own error rate that I then have to measure.

**6. You run evals in pytest. How do you decide between one assertion per case and a threshold on the whole run?**
Per-case assertions are for rules where one failure is a defect: schema validity, no invented entities, no personal data in the output. Aggregate thresholds are for rates such as recall, where some failures are expected. If I assert a rate per case the suite is permanently red, and model non-determinism makes individual cases flip. I also run the system once in a session fixture so the tests share one set of outputs.

**7. Your recall metric jumped from 20% to 71% after a scorer change, with no change to the system. What happened and what do you do?**
The scorer was comparing raw strings and counting format differences such as "5mg" against "5 mg" as errors; adding normalisation removed those false failures. I would re-run the baseline with the new scorer, since old and new numbers are not comparable, review the normalisation rules with a domain expert so none of them hides a real error, and note the scorer version with each run.

**8. How do you check that a model has not invented content in an extraction task?**
For entity-like fields I check that each extracted value appears in the source text after normalisation, with an alias table for known synonyms. It needs no reference, so it can run on all production outputs. It has false alarms for paraphrases and synonyms, so I review a sample of its failures, and for free-text fields where string matching is not enough I use a judge asked specifically whether each claim is supported by the source.

## Exercises

Solutions are in `code/ch05/solutions/`.

1. **Aliases for the must-not-invent check.** A transcript says "I take Ventolin when I'm wheezy" and the record lists salbutamol. The current check calls that invented. Add an alias table mapping generic names to brand names and make the check accept either. Solution: `ex1_aliases.py`.
2. **Name-only recall.** Compute medication recall counting a medication as found if its name matches, ignoring dose and frequency. Compare it with the strict recall of 71% and explain the difference. Solution: `ex2_name_recall.py`.
3. **Unit conversion.** Extend `norm_dose` so that "1 g" equals "1000 mg" and "0.5 mg" equals "500 mcg", while "5 mg" still differs from "5 g". Solution: `ex3_units.py`.
4. **A Kvartal scorer.** Kvartal returns `{"metric": "revenue", "value": 4.21, "unit": "billion USD", "period": "Q3 2026"}`. Write a schema for it and a scorer that passes when the metric and period match exactly and the value is within 0.5% after converting units to a common scale. Write six test outputs, three that should pass and three that should fail for different reasons. There is no solution file.
5. **Change the thresholds.** In `test_journa_eval.py`, make the suite pass without changing Journa by lowering thresholds and marking known failures with `pytest.mark.xfail`. Then write down which of those changes you would be willing to defend to Journa's clinical lead, and which you would not. There is no solution file.
