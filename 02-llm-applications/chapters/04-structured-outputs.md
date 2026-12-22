# Chapter 4: Structured outputs and extraction

## What you will learn

- Why code needs model output in a fixed shape, and what JSON and JSON Schema are.
- The four ways "please reply in JSON" fails, and how to catch each one.
- How to define the shape once with Pydantic, validate every reply, and repair invalid ones with a capped retry loop.
- What a provider's structured-outputs feature guarantees (the shape) and what it does not (the truth).
- How to design a schema that helps the model: descriptions, enums, required and optional fields, and a value for "not stated".
- How to make extraction checkable with evidence quotes, normalise values in code, and measure field-level accuracy.

Chapter 3 produced text for a person to read. Most LLM features produce text for a program to read: a record to store, a category to route on, fields to fill a form. This chapter is about getting that output in a shape code can rely on, and about the larger problem that remains once the shape is right.

The running case is Journa, a clinical note-taker that turns a doctor–patient conversation into a structured medical record. The transcripts are fictional and the medical content is illustrative only; nothing in this chapter is clinical guidance. All code is in `code/ch04/`. Run it from the `code/` folder.

## Why code needs structured output

A model returns a string. A person can read "she should take 500 mg of paracetamol four times a day" and act on it. A program that has to store the dose in a column, show the medication list in a table and warn about interactions cannot. It needs to know where the dose is, that it is always there or explicitly absent, and what type it has.

**Structured output** is model output in a predefined, machine-readable shape, with named fields of known types. **Extraction** is the most common use: reading unstructured text and filling such a shape from it. The same mechanism covers classification (one field with a fixed set of values), routing, form filling and any case where the next step is code.

The contract between the model and your code needs two things: a format and a description of the shape.

## JSON and JSON Schema from zero

**JSON** (JavaScript Object Notation) is the text format nearly every API uses for data. It has six kinds of value: an object (named fields in braces), an array (an ordered list in square brackets), a string in double quotes, a number, `true` or `false`, and `null` for "no value". Here is a small record:

```json
{
  "symptoms": ["sore throat", "dry cough"],
  "medications": [
    {"name": "paracetamol", "dose": "500 mg", "frequency": "four times a day"}
  ],
  "plan": "Rest and fluids."
}
```

Models write JSON well, because their training data is full of it. JSON itself says nothing about which fields must exist or what types they have. `{"symptom": "cough"}` is perfectly valid JSON and useless to code expecting the record above.

**JSON Schema** is a standard for describing the shape of a JSON value, itself written in JSON. A schema for one medication:

```json
{
  "type": "object",
  "properties": {
    "name": {"type": "string"},
    "dose": {"type": "string"},
    "frequency": {"type": "string"}
  },
  "required": ["name", "dose", "frequency"]
}
```

`type` says what kind of value is allowed. `properties` lists an object's fields and the schema for each. `required` lists the fields that must be present; a property not in `required` may be left out. Other keywords you will meet: `items` (the schema for each element of an array), `enum` (a fixed list of allowed values), `description` (free text explaining a field), `anyOf` (the value may match any one of several schemas, which is how "a string or null" is written), and `additionalProperties: false` (no fields beyond the listed ones).

**Schema validation** is checking a value against a schema and getting back either "valid" or a list of the places where it does not match. JSON Schema is the common language here: it is what you send to a provider to describe the output you want and, in chapter 5, the inputs of a tool. You will rarely write it by hand.

## Case: Journa asks for JSON in the prompt

Journa's first version does the obvious thing. The prompt describes the JSON in words (`ch04/prompts.py`):

```text
Extract a medical record from the consultation transcript below.

Reply with a JSON object with these keys:
- "symptoms": a list of strings
- "medications": a list of objects, each with "name", "dose" and "frequency"
- "plan": a string

<transcript>
{transcript}
</transcript>
```

The application code parses the reply and uses it:

```python
def naive_extract(text: str) -> str:
    """Parse the reply and use it the way application code would."""
    record = json.loads(text)
    doses = [m["dose"].upper() for m in record["medications"]]
    return f"{len(record['symptoms'])} symptoms, doses {doses}, plan: {record['plan'][:30]}..."
```

There are four test transcripts in `data/transcripts/`, each a consultation of 15 to 20 lines. The model is scripted (`ch04/scripted_journa.py`): for each transcript it returns prepared replies, one per attempt, with deliberate flaws of the kinds real models produce. A live model would produce these flaws occasionally and unpredictably, not once per transcript on schedule, which is exactly why you need code that handles them every time.

```text
$ python -m ch04.ask_json
J-1041: FAILED JSONDecodeError: Expecting value: line 1 column 1 (char 0)
J-1042: FAILED KeyError: 'plan'
J-1043: FAILED AttributeError: 'int' object has no attribute 'upper'
J-1044: ok     3 symptoms, doses ['20 MG', '400 MG'], plan: No running for two weeks, ice ...
```

Three crashes and one success, and each line is a different failure mode.

**Prose around the JSON.** The reply for J-1041 began "Here is the structured record for this consultation:", then a fenced code block, then "Let me know if you would like any changes." The JSON inside was fine. `json.loads` fails at the first character.

**A missing field.** The reply for J-1042 was valid JSON with no `plan`. The code fails later, wherever `plan` is first used, which in a real system could be three functions away from the model call.

**Wrong types.** For J-1043 the model wrote the dose as the number `5` and `symptoms` as one comma-separated string. The crash here is lucky. The quieter version is `len(record["symptoms"])` returning 45, the number of characters, and nobody noticing.

**Invented values.** J-1044 parsed and ran. This is the transcript:

```text
DOCTOR: OK. For the knee, take ibuprofen with food when it's bad. Keep taking the omeprazole, it'll protect your stomach.
```

and this is what the model returned for that medication:

```json
{"name": "ibuprofen", "dose": "400 mg", "frequency": "three times a day with food"}
```

Nobody said 400 mg, and nobody said three times a day. The model was asked for a dose, a common adult dose of ibuprofen is the most plausible thing to write, and it wrote it. This is the failure chapter 1 called hallucination, a fluent statement that is not true, and it is the only one of the four that no parser will ever catch. The record looks perfect.

The first three failures are problems of shape, and the next sections solve them completely. The fourth is a problem of truth, and the second half of the chapter is about it.

## Defining the shape with Pydantic

Pydantic is the standard Python library for declaring data shapes as classes and validating data against them. A **Pydantic model** is a class whose annotated attributes define the fields and types of a piece of data. (The word "model" is unfortunate here. In this chapter "Pydantic model" or "schema" means the class, and "the model" alone means the language model.) Journa's first schema, `ch04/schema_v1.py`:

```python
from pydantic import BaseModel


class Medication(BaseModel):
    name: str
    dose: str
    frequency: str


class Record(BaseModel):
    symptoms: list[str]
    medications: list[Medication]
    plan: str
```

One class gives you three things. `Record.model_validate_json(text)` parses a string and returns a typed `Record` or raises a `ValidationError` listing every mismatch. `Record.model_json_schema()` produces the JSON Schema, so you never write it by hand; `python -m ch04.schema_v1` prints it. And the rest of your code gets `record.medications[0].dose` with editor completion and type checking, in place of dictionary lookups that fail at run time.

Pydantic's default validation is moderately strict in the way you want here: it will not turn the number `5` into the string `"5"`, and it will not accept a string where a list is declared.

## Validating, and the repair loop

With a schema, the handling of a reply becomes three steps: pull the JSON out of the reply, validate it, and if it is invalid, tell the model what was wrong and ask again. The third step is the **repair loop**: a bounded retry in which each attempt sends the validation errors back to the model.

Pulling the JSON out deals with the prose-and-fences failure without a model call:

```python
def extract_json(text: str) -> str:
    """Return the outermost {...} in the reply, dropping any prose or code fence around it."""
    start, end = text.find("{"), text.rfind("}")
    return text[start : end + 1] if 0 <= start < end else text
```

The loop itself is in `ch04/structured.py`:

```python
def ask_structured(model, prompt, schema, system="", max_attempts=3, log=lambda line: None):
    """Ask for `schema`; on a validation error send the error back, up to `max_attempts` calls."""
    messages: list[Message] = [user(prompt)]
    for attempt in range(1, max_attempts + 1):
        reply = model.chat(messages, system=system)
        if reply.stop_reason == "max_tokens":
            raise TruncatedOutput("reply hit the output limit; raise max_tokens or split the input")
        try:
            value = schema.model_validate_json(extract_json(reply.text))
            log(f"attempt {attempt}: valid")
            return value
        except ValidationError as error:
            problems = describe(error)
            log(f"attempt {attempt}: invalid\n{problems}")
            messages.append(assistant(reply))
            messages.append(
                user(
                    "Your reply did not match the schema. Problems:\n"
                    f"{problems}\n"
                    "Reply again with the complete corrected JSON object and nothing else."
                )
            )
    raise StructuredOutputError(f"no valid {schema.__name__} after {max_attempts} attempts")
```

Four decisions in that function are worth noticing.

The error goes back specifically. `describe` turns Pydantic's error into lines such as `medications.1.dose: Input should be a valid string`. "That was wrong, try again" gives the model nothing to work with; the path and the message usually fix it in one round.

The failed reply stays in the conversation. The model sees its own output and the complaint about it, so it can correct the one field instead of starting again and making a different mistake.

The attempts are capped. A model that fails three times will usually fail a fourth, and every retry resends the whole growing conversation, so cost rises faster than the attempt count. Exercise 1 measures it: with a model that never fixes its reply, a cap of 3 sends about 15 times the input tokens of a single call, and a cap of 6 about 65 times (estimated counts from the scripted run). After the cap, raise an error and let the caller decide: queue the item for a person, or fall back to another model.

Truncation is not repaired. Chapter 2 introduced the stop reason, the field that says why the model stopped. If it is `max_tokens`, the reply was cut off at the output limit and the JSON is incomplete. Asking again with the same limit produces the same cut, so the function raises a different error straight away. The fix is a higher limit or a smaller input.

Running the four transcripts through it (`ch04/extract_v1.py`):

```text
$ python -m ch04.extract_v1
J-1041
  attempt 1: valid
J-1042
  attempt 1: invalid
    - plan: Field required
  attempt 2: valid
J-1043
  attempt 1: invalid
    - symptoms: Input should be a valid array
    - medications.0.dose: Input should be a valid string
    - medications.1.dose: Input should be a valid string
  attempt 2: invalid
    - medications.1.dose: Input should be a valid string
  attempt 3: valid
J-1044
  attempt 1: valid

Medications in the validated records:
  J-1041  paracetamol          dose='500 mg'   frequency='four times a day'
  J-1042  amlodipine           dose='5 mg'     frequency='once a day'
  J-1042  hydrochlorothiazide  dose='12.5 mg'  frequency='once a day in the morning'
  J-1043  amoxicillin          dose='5 ml'     frequency='three times a day'
  J-1043  ibuprofen            dose='100 mg'   frequency='as needed'
  J-1044  omeprazole           dose='20 mg'    frequency='once a day'
  J-1044  ibuprofen            dose='400 mg'   frequency='three times a day with food'
```

All four records now validate. The fenced reply needed no retry, the missing field took one, and the type errors took two. Every shape problem is gone.

## Valid is not the same as true

Look at J-1043 more closely, because the repair loop did something there that the log does not advertise. The doctor said:

```text
DOCTOR: That's fine to use. Give her the ibuprofen when she's uncomfortable, and follow the dosing on the bottle for her weight.
```

No dose. On attempts 1 and 2, the model wrote `"dose": null` for the ibuprofen, which is the honest answer. The schema says `dose: str`, so validation rejected it, twice, with "Input should be a valid string". On attempt 3 the model gave the validator what it demanded: `"dose": "100 mg"`.

The schema forced an invention. A required string field tells the model that a value must be produced, and the repair loop enforces it. J-1044's 400 mg came from the same pressure, applied by the prompt alone. And J-1042 has a different error: the doctor said "increase the amlodipine from 5 to 10 milligrams", and the record says 5 mg, the old dose.

So the validated output contains two invented doses, one invented frequency and one misread dose, and every record passed. Validation checks that a value has the right type in the right place. It cannot check that the value is what the transcript says. The rest of the chapter works on that, in three moves: a schema that makes the honest answer expressible, evidence that makes each value checkable, and code that does the checking.

## Schema design that helps the model

The model reads your schema. Field names and descriptions are prompt text, and the choices you make in the schema change what the model writes. Journa's second schema, `ch04/schema_v2.py`:

```python
Frequency = Literal[
    "once_daily", "twice_daily", "three_times_daily", "four_times_daily", "as_needed", "not_stated"
]


class Medication(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(description="Drug name as said in the transcript, lower case.")
    dose: str | None = Field(
        description="Amount per administration with its unit, as said, e.g. '500 milligrams' or '5 millilitres'. "
        "null if no dose is said in the transcript."
    )
    dose_evidence: str | None = Field(
        description="Exact quote from the transcript that states the dose. null if dose is null."
    )
    frequency: Frequency = Field(description="How often it is taken. 'not_stated' if the transcript does not say.")
    frequency_evidence: str | None = Field(
        description="Exact quote from the transcript that states the frequency. null if frequency is 'not_stated'."
    )
```

The design rules behind it:

**Clear names and descriptions.** `dose` with a description that gives the unit convention and an example is a small instruction placed exactly where the model needs it. Name fields for what they contain (`follow_up`, not `fu` or `field_7`), and describe anything a new colleague would have to ask about.

**Enums for closed sets.** An **enum** is a field restricted to a fixed list of values. In version 1, frequency was free text, and the four records contain "once a day", "once a day in the morning" and "three times a day with food". Code that needs to count daily doses would have to parse those. With an enum the model does the mapping and validation rejects anything else. Use one whenever the downstream code branches on the value.

**A place for "not stated".** This is the change that removes the pressure to invent. For free-text fields, allow `null` and say when to use it. For enums, add a member such as `not_stated`. Either way the honest answer is now valid. Distinguish the cases your users care about: "not stated" (the transcript is silent) is different from "none" (the doctor said no medication), and a schema that merges them loses information.

**Required versus optional.** These are two separate questions. Must the key be present? Must it have a value? Prefer keys that are always present with a value that may be null (`dose: str | None` with no default) over keys that may be absent. A model that must write `"dose": null` has made a decision you can see; a model that may omit the key might simply have forgotten it. Provider structured-output features push the same way: OpenAI's requires every field to be listed as required and represents an optional value as a union with null.

**Keep it flat and small.** Deep nesting and dozens of fields make errors more likely and repairs longer. If a record has forty fields, consider two calls with twenty each.

**`extra="forbid"`** produces `additionalProperties: false`, so a misspelled or made-up field is an error and not silently dropped. Providers' structured-output features require it.

The prompt for version 2 embeds the generated schema and states the rule with its reason, as chapter 3 recommended:

```text
- Record only what is said in the transcript. If a dose is not said, set "dose" to null.
  Do not fill in a usual dose: a clinician signs this record, and a plausible invented dose
  is more dangerous than an empty field.
```

## Evidence quotes, checked in code

An **evidence quote** is a verbatim passage from the source that the model returns alongside an extracted value to show where the value came from. Asking for it helps in two ways. Having to find a quote pulls the model back to the text. And a quote can be checked by a program: either that string is in the transcript or it is not. The check is in `ch04/evidence.py`:

```python
def quote_in(transcript: str, quote: str | None) -> bool:
    return bool(quote) and _squash(quote) in _squash(transcript)
```

`_squash` lower-cases and collapses whitespace, so a line break inside a quote does not cause a false alarm. `verify` applies the check to each medication. When a dose's quote is not in the transcript, or the number in the dose does not appear in its quote, it removes the dose and adds a line to a review list for a person. The schema also enforces, with a Pydantic validator, that a dose cannot be given without a quote; that is a shape rule, so the repair loop handles it.

Running version 2 (`ch04/extract_v2.py`):

```text
$ python -m ch04.extract_v2
J-1041
  attempt 1: valid
  paracetamol          dose='500 mg'   frequency=four_times_daily
  follow-up: None -> None
J-1042
  attempt 1: invalid
    - medications.1.frequency: Input should be 'once_daily', 'twice_daily', 'three_times_daily', 'four_times_daily', 'as_needed' or 'not_stated'
  attempt 2: valid
  amlodipine           dose='5 mg'     frequency=once_daily
  hydrochlorothiazide  dose='12.5 mg'  frequency=once_daily
  follow-up: 'two weeks' -> 2026-11-24
J-1043
  attempt 1: valid
  amoxicillin          dose='5 ml'     frequency=three_times_daily
  ibuprofen            dose=None       frequency=as_needed
  follow-up: None -> None
  REVIEW ibuprofen.dose '5 millilitres': quote not in transcript: "Give her 5 millilitres of ibuprofen when she's uncomfortable"
J-1044
  attempt 1: valid
  omeprazole           dose='20 mg'    frequency=once_daily
  ibuprofen            dose=None       frequency=as_needed
  follow-up: 'four weeks' -> 2026-12-11
```

Three things happened.

In J-1044 the ibuprofen dose is `None`. Given a valid way to say "not stated" and a reason to use it, the scripted model, like most real ones most of the time, uses it.

In J-1043 the model still invented a dose, and invented a quote to go with it by stitching two real sentences together. A "not stated" option lowers the rate of invention; it does not bring it to zero. The quote check caught it, because the stitched sentence is not in the transcript. The value was removed and the field sent for review.

In J-1042 the amlodipine dose is still 5 mg. The quote, "increase the amlodipine from 5 to 10 milligrams", is real, and it contains the number 5. The model quoted the right sentence and read the wrong number out of it. An evidence check proves the quote exists. It does not prove the value follows from the quote. Exercise 3 adds a rule that flags any dose whose quote contains more than one number, which catches this case at the cost of sending some correct values to review as well.

That trade is the general shape of extraction in a domain where errors matter: the model extracts, code verifies what it can, and anything unverified goes to a person, with the quote shown next to the value so that the review takes seconds. For Journa, a clinician signs every record anyway; the engineering goal is to make sure they are looking at the fields that need it.

One practical note: some providers offer a citations feature that returns source locations with the answer (chapter 10 covers it). On the Anthropic API it cannot be combined with structured outputs, so quote fields inside your own schema, checked by your own code, are the usual pattern for extraction.

## Normalising in code

The version 2 output above shows `dose='500 mg'` although the model wrote "500 milligrams". That conversion happened in code. The division of labour is deliberate: the model copies what was said, as said, and deterministic code converts it to the stored form.

```text
$ python -m ch04.normalise
dose           '500 milligrams' -> '500 mg'
dose                    '500mg' -> '500 mg'
dose                    '0.5 g' -> '500 mg'
dose          '12.5 milligrams' -> '12.5 mg'
dose            '5 millilitres' -> '5 ml'
dose               'one tablet' -> None
...
follow-up     'two weeks' after 2026-11-10 -> 2026-11-24
...
follow-up       '10 days' after 2026-11-10 -> 2026-11-20
follow-up   'next spring' after 2026-11-10 -> None
```

There are three reasons to do it this way. Unit conversion and date arithmetic are exact tasks, and code never gets 0.5 g wrong. A value copied verbatim can be matched against its evidence quote; a value the model has already converted cannot. And "two weeks" becomes a date only relative to the visit date, which your code knows for certain and the model would have to be told. When the normaliser cannot read a value it returns `None`, and the caller treats that as a field for review instead of guessing.

## Provider structured outputs: constrained decoding

So far the shape has been enforced after the fact. Providers now offer a way to enforce it during generation. You send the JSON Schema with the request, and the provider guarantees the reply matches it.

The mechanism is **constrained decoding**. Chapter 1 described generation as repeatedly choosing the next token from a probability distribution. With a schema in force, at each step the provider rules out every token that would make the output invalid: after `"frequency": "` only tokens that continue one of the six enum values are allowed, and after the last required field only a closing brace is. The model cannot produce a missing field, a wrong type or prose around the JSON, because those token sequences are never available.

This removes the first three failure modes at the source, and with them most of the need for the repair loop. It does not touch the fourth. Constrained decoding guarantees that `dose` is a string or null. It has no idea whether 400 mg was said. A schema with `dose: str` and constrained decoding is the J-1043 situation with no escape at all: the model must emit a string, so it will. The schema design and evidence checks above matter more with this feature, not less.

Other limits to know. Each provider supports a subset of JSON Schema, so some constraints (numeric ranges, string lengths) are either unsupported or checked on your side. A reply cut off by the output limit, or a refusal, can still fail to match, so check the stop reason before using the result. And code-level rules such as "a dose needs a quote" are beyond any schema, so keep validating with Pydantic after the call. The repair loop remains what you use with models and providers that lack the feature, and for those code-level rules.

## Long inputs

A twelve-minute consultation fits comfortably in one request. A two-hour case conference or a 90-page document may fit in the context window (the limit on how much text a model can take in one call) and still extract badly: recall drops for details in the middle of very long inputs, and a big record can exceed the output limit. Chapter 6 covers context in depth; for extraction the working approach is:

- Split the input at natural boundaries (speaker turns, sections), with a little overlap so that a sentence cut at a boundary appears whole in one chunk.
- Extract from each chunk with the same schema.
- Merge in code: union the lists, de-duplicate by a key such as the drug name, and treat a conflict between chunks as a review item, not something to resolve silently. Exercise 4 builds the merge.
- Expect the same entity to appear in several chunks with partial information: the drug named early, its dose corrected forty minutes later.

Always check the stop reason. A record cut off at the output limit is the one shape failure that a repair message will not fix.

## Classification is a one-field structured output

Classification, assigning one of a fixed set of categories, needs no separate technique. It is a schema with one enum field (`ch04/classify.py`):

```python
class Visit(BaseModel):
    model_config = ConfigDict(extra="forbid")

    visit_type: Literal["new_problem", "follow_up", "medication_review"] = Field(
        description="new_problem: the patient presents a complaint not seen before. "
        "follow_up: a review of a condition already being treated. "
        "medication_review: the visit is only about adjusting or renewing medication."
    )
```

```text
$ python -m ch04.classify
J-1041: new_problem  (1 call)
J-1042: follow_up    (2 calls)
   first reply rejected: - visit_type: Input should be 'new_problem', 'follow_up' or 'medication_review'
J-1043: new_problem  (1 call)
J-1044: new_problem  (1 call)
```

The first reply for J-1042 was `"Follow-up visit"`: right in meaning, useless to a `match` statement. The enum caught it and one repair fixed it; with constrained decoding it could not have been written. The definitions of the categories live in the field description, where the boundaries between them belong. If you want the model's reasoning, add a `reason` string field before `visit_type` so that it is written first, for the same reason chapter 3 put thinking before the answer. Chapter 12 discusses when a classifier that is not an LLM is the better choice.

## Checking extraction with field-level accuracy

"It looks right" does not survive contact with the amlodipine dose. To know how good an extractor is, compare its output with records a person has filled in by hand, one field at a time. **Field-level accuracy** is the share of labelled fields for which the extracted value equals the expected value, reported per field as well as overall.

`data/labels.json` holds the expected values for the four transcripts: the symptom list, the medication names, and each medication's dose and frequency, 22 fields in all. `ch04/accuracy.py` normalises both sides the same way and counts:

```text
$ python -m ch04.accuracy
v1 schema, repair loop
  symptoms 4/4   medication names 4/4   dose 4/7   frequency 6/7
  all fields 18/22 = 82%
  miss: J-1042 amlodipine.dose: got '5 mg', expected '10 mg'
  miss: J-1043 ibuprofen.dose: got '100 mg', expected None
  miss: J-1044 ibuprofen.dose: got '400 mg', expected None
  miss: J-1044 ibuprofen.frequency: got 'three_times_daily', expected 'as_needed'
v2 schema, repair loop
  symptoms 4/4   medication names 4/4   dose 5/7   frequency 7/7
  all fields 20/22 = 91%
  miss: J-1042 amlodipine.dose: got '5 mg', expected '10 mg'
  miss: J-1043 ibuprofen.dose: got '5 ml', expected None
v2 schema, repair loop, evidence check
  symptoms 4/4   medication names 4/4   dose 6/7   frequency 7/7
  all fields 21/22 = 95%
  miss: J-1042 amlodipine.dose: got '5 mg', expected '10 mg'
```

These figures come from the scripted model and four transcripts; they illustrate the method and measure nothing real. What the method shows is real, though. The overall number hides where the risk is: version 1 is "82% accurate" while getting three of seven doses wrong, and dose is the field where an error does harm. Report per field, and decide per field what accuracy is acceptable. List the misses, because each one is a specific thing to fix. And count an invented value separately from a missing one when you look at them: an empty dose sends a clinician back to the patient, and a wrong dose may not be questioned at all.

Two honest limits. Exact comparison works for doses and enums and is too strict for free text: the symptom lists match here only because the scripted outputs use the labels' wording, and the `plan` field is not scored at all, since two correct summaries rarely match word for word. And four transcripts is a demonstration, not a test set. Book 5 of this series covers scoring free text, how many examples you need, and how to build the labelled set.

## Tool walkthrough: Pydantic with a provider's structured outputs

The plain-Python pipeline was: put the schema in the prompt, parse, validate, repair. A provider's structured-outputs feature replaces the first, second and fourth steps for shape errors. Pydantic stays, as the place the schema is defined and the type you get back.

The Anthropic code below follows the reference material in Anthropic's `claude-api` skill for Claude Code (read 1 December 2026). It was not executed for this book, because it needs an API key. Never put a key in code; the client reads it from the environment, as chapter 2 described.

```python
import anthropic

from ch04.prompts import prompt_v2
from ch04.schema_v2 import Record

client = anthropic.Anthropic()
prompt = prompt_v2(transcript)  # the transcript and the rules

response = client.messages.parse(
    model="claude-opus-5-5",
    max_tokens=16000,
    messages=[{"role": "user", "content": prompt}],
    output_format=Record,
)

if response.stop_reason in ("max_tokens", "refusal"):
    raise RuntimeError(f"no usable record: {response.stop_reason}")
record = response.parsed_output  # a validated Record instance
```

`messages.parse` converts the Pydantic class to JSON Schema, sends it with the request, and validates the reply into `response.parsed_output`. The model name is the default the reference gives at the time of writing; use whichever current model you have chosen. Underneath, the API parameter is `output_config`, which you can use directly with a hand-written schema:

```python
response = client.messages.create(
    model="claude-opus-5-5",
    max_tokens=16000,
    messages=[{"role": "user", "content": prompt}],
    output_config={"format": {"type": "json_schema", "schema": Record.model_json_schema()}},
)
```

Points from the same reference that affect design:

- Every object in the schema needs `additionalProperties: false`, which is what `extra="forbid"` produces.
- Numeric and string-length constraints and recursive schemas are not supported by the constrained decoder. The Python SDK removes unsupported constraints from the schema it sends and checks them on your side when it validates.
- The first request with a new schema is slower while the schema is compiled; the compiled form is cached for 24 hours.
- A refusal or a reply cut off at `max_tokens` may not match the schema, hence the stop-reason check.
- The feature cannot be combined with the citations feature.

With this in place, `prompt_v2` no longer needs to paste the schema into the prompt text, and `ask_structured` is needed only for code-level rules. Everything after the call is unchanged: `verify(record, transcript)`, the normalisers and the accuracy script do not care how the record was obtained.

**OpenAI's equivalent.** OpenAI's structured-outputs guide (`developers.openai.com/api/docs/guides/structured-outputs`, checked 1 December 2026) shows the same pattern on its Responses API: `client.responses.parse(...)` with `text_format=` set to a Pydantic class, and the result in `response.output_parsed`. The raw form is a `text` parameter containing a `format` of type `json_schema` with `strict` set to true. The guide's main schema rules are that every field must be listed as required (an optional value is written as a union with null), that objects must set `additionalProperties: false`, and that the root must be an object. A refusal comes back as a content item of type `refusal` in place of the parsed output.

**Instructor** is an open-source library that offers this workflow across many providers: you pass a Pydantic class as the response model, and it handles the schema, the parsing and validation retries. It is a reasonable choice when you use several providers or models without native structured outputs. The trade, discussed in chapter 13, is one more layer between you and the request that is actually sent.

## Common mistakes

- **Parsing with `json.loads` and hoping.** Every reply goes through a schema, or it will fail somewhere less convenient.
- **Required string fields for things that may not be in the source.** This manufactures invented values. Give every such field a "not stated" value and a description that says when to use it.
- **Believing that structured outputs fix hallucination.** Constrained decoding guarantees the shape. A well-formed false record is still false.
- **Retrying without the error, or without a cap.** Send the specific validation errors back, keep the failed reply in the conversation, and stop after two or three attempts.
- **Retrying a truncated reply.** Check the stop reason; raise the output limit or split the input.
- **Asking the model to convert units and dates.** Have it copy what was said and convert in code.
- **Free text where the code branches.** If a `match` statement reads the field, make it an enum.
- **Evidence quotes that nobody checks.** An unchecked quote is decoration. Verify each one against the source in code, and remember that a real quote can still be misread.
- **One accuracy number.** Report per field, list the misses, and weight the fields by what an error costs.
- **Field names like `val2`.** The model reads the schema. Names and descriptions are part of the prompt.
- **Silently merging "not stated", "none" and "could not read".** They mean different things to the person using the record.

## Summary

Code needs model output in a known shape. JSON is the format, JSON Schema describes the shape, and a Pydantic model lets you define that shape once and get the schema, the validation and the typed object from it. Asking for JSON in the prompt fails in four ways: prose around the JSON, missing fields, wrong types and invented values. Validation with a capped repair loop fixes the first three, and provider structured outputs prevent them during generation through constrained decoding.

None of that addresses the fourth. A required field makes a model produce a value whether or not the source contains one, and Journa's repair loop pushed the model from an honest null to an invented dose. The remedies are in the schema and around it: a "not stated" value, enums, descriptions, evidence quotes that code checks against the source, normalisation in code, and a review queue for whatever cannot be verified. Field-level accuracy against a small labelled set tells you which fields to worry about. In the scripted run, the changes took dose accuracy from 4 of 7 to 6 of 7, and the remaining error, a real quote misread, shows why a person still signs the record.

## Terms introduced

- **structured output**: model output in a predefined machine-readable shape, with named fields of known types.
- **JSON**: a text format for data built from objects, arrays, strings, numbers, booleans and null.
- **JSON Schema**: a standard, written in JSON, for describing the allowed shape of a JSON value.
- **schema validation**: checking a value against a schema and reporting where it does not match.
- **Pydantic model**: a Python class whose annotated attributes define a data shape that Pydantic can validate and convert to JSON Schema.
- **repair loop**: a capped retry in which the validation errors from an invalid reply are sent back to the model so it can correct them.
- **constrained decoding**: restricting the tokens a model may choose at each step so that its output is guaranteed to match a schema.
- **extraction**: reading unstructured text and filling a predefined structure with the facts it contains.
- **enum**: a field restricted to a fixed list of allowed values.
- **evidence quote**: a verbatim passage from the source, returned with an extracted value to show where it came from.
- **field-level accuracy**: the share of labelled fields where the extracted value equals the expected one, reported per field.

## Interview questions

**1. You need a model to return data your code will store. How do you make that reliable?**
Define the shape as a schema, in Python a Pydantic model, and use the provider's structured-outputs feature so the reply is guaranteed to match it. Validate on my side anyway, for rules the schema cannot express and for truncated or refused replies. Where the provider has no such feature, put the schema in the prompt, validate, and run a capped repair loop that sends the errors back. Then deal separately with whether the values are correct.

**2. What does constrained decoding guarantee, and what does it not?**
It guarantees the output is valid against the schema: correct fields, types and enum values, with no extra text. It does this by masking tokens that would break the schema at each generation step. It guarantees nothing about correctness. If the schema demands a dose and the source has none, the model will produce a well-formed dose. It also covers only the supported subset of JSON Schema, and a truncated or refused reply can still fail to match.

**3. Your extractor sometimes returns values that are not in the source document. What do you change?**
First the schema: make "not stated" a valid answer for every field that can be absent, with a description saying when to use it, and tell the model why an empty field is better than a guess. Then require an evidence quote per important field and verify in code that each quote appears in the source; send failures to review. Measure the rate of invented values on a labelled set before and after, per field.

**4. Describe a repair loop. What are its failure modes?**
After an invalid reply, append the reply and a message listing the validation errors, and ask for a corrected object, up to a small cap. It fails when the cap is missing (cost grows quickly because each retry resends the conversation), when the error message is too vague to act on, when the reply was truncated (retrying cannot help), and, most subtly, when the schema is wrong for the data: the loop will pressure the model into inventing a value to satisfy a required field.

**5. How do you decide whether a field is required, nullable, or an enum?**
An enum whenever code branches on the value or it will be aggregated. For everything else I ask whether the source can lack it; if so the field is nullable, or the enum gets a "not stated" member. I prefer keys that are always present with nullable values over keys that may be absent, because an explicit null is a visible decision and an omitted key may be an oversight. Structured-output features on some providers require this form anyway.

**6. Why normalise units and dates in code and not in the prompt?**
Conversion is exact work, and code does it the same way every time. Keeping the model's output verbatim also keeps it checkable against an evidence quote, which a converted value is not. Relative dates need a reference date that the application knows for certain. And when normalisation fails, code can say so explicitly and route the field to review, where a model would produce a plausible guess.

**7. How would you evaluate an extraction feature before shipping it?**
Hand-label a set of representative documents, including hard ones: missing values, corrections, ambiguous wording. Compare field by field after normalising both sides, and report accuracy per field with the list of misses, separating wrong values from missing ones. Set the acceptable level per field according to the cost of an error. Rerun on every change to the prompt, schema or model. Free-text fields need a different scorer, such as human review or a model-based judge.

**8. When would you use tool calling instead of structured outputs to get JSON?**
They use the same schema machinery for different purposes. Structured outputs are for the final answer in a shape. Tool calling is for the model asking my code to do something and continuing with the result. Before structured outputs existed, forcing a single tool call was the usual way to get JSON, and it is still seen in older code. For plain extraction or classification I would use structured outputs.

## Exercises

Solutions are in `code/ch04/solutions/`.

1. **The cost of the cap.** Script a model that returns the same invalid record every time. Run `ask_structured` with caps of 1, 3 and 6, and report the number of calls and the input tokens sent for each. Wrap it in a function that returns `None` on failure so that a caller can queue the item for review. (`ex1_attempt_cap.py`)
2. **A validator the repair loop can use.** Add a Pydantic `field_validator` to the version 2 record that rejects a `follow_up` the code cannot turn into a date, with an error message that tells the model what form to use. Show a reply being rejected and then repaired. (`ex2_follow_up_validator.py`)
3. **Closing the remaining error.** The evidence check passed the wrong amlodipine dose because the quote was real. Write a rule that flags a dose whose evidence quote contains more than one distinct number, run it over the four transcripts, and say what it would cost on a larger set. (`ex3_dose_change_check.py`)
4. **Merging chunks.** Write `merge(parts)` for records extracted from consecutive chunks of one long transcript: union the symptoms, de-duplicate medications by name, fill a missing dose from a later chunk, and raise an error when two chunks disagree. (`ex4_merge_chunks.py`)
