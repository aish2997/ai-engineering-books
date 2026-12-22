# Chapter 8: Error analysis: reading traces and deciding what to fix

## What you will learn

- What to look at in a trace, and why you read outputs before you choose metrics.
- A repeatable procedure: gather 50–100 traces, write a free-form note on each (open coding), group the notes into named failure modes (axial coding), count them, and stop when new traces stop producing new categories.
- How to separate a symptom from its root cause: retrieval, prompt, model, tool, code or data.
- How to prioritise failure modes by frequency × severity and turn each into a targeted scorer and a slice of the dataset.
- How to use a model to help group notes, with a person checking its work.
- How to build a small trace viewer so that reading is fast, and how the same work looks in Langfuse.

## What error analysis is

**Error analysis** is the practice of reading a sample of your system's outputs, working out what went wrong in each, and grouping what you find into a short list of named problems with counts. Each named problem is a **failure mode**: a distinct, recurring way in which the system fails, such as "states a delivery date that is not in the order record".

It is the highest-value activity in evals, and it is the one no metric can do for you. A metric tells you how often something went wrong according to a scorer somebody wrote earlier. It does not tell you what went wrong, whether the scorer is looking at the right thing, or what to change. A pass rate of 81% is consistent with one bug that breaks a fifth of requests and with fifty unrelated small problems. Those two situations call for completely different work, and the number is the same.

The output of error analysis is a table: failure modes, how often each occurs, how bad each is, and where each comes from. That table tells you what to fix first, which scorers to write, and which slices of the dataset to track. Chapters 5 and 6 assume you know what to score. This chapter is how you find out.

## What a trace is and what to look at in one

A trace, introduced in chapter 2, is the recorded sequence of steps a system took to handle one request. Error analysis is done on traces, not on final outputs alone, because the final output shows you that something went wrong and the steps show you where. Reading traces for this purpose is called **trace review**.

Helpline, the support assistant for an online electronics shop, handles a message in three stages. A first model call (the router) decides whether the message needs an order lookup. If it does, the `lookup_order` tool, a function the system can call to fetch an order record, runs. A keyword search then picks one policy document from the shop's knowledge base; fetching relevant text to put in front of the model is called retrieval, and chapter 9 covers it in depth. Finally a second model call writes the answer from the customer's message, the policy document and the lookup result. The code is `code/ch08/helpline.py`, and each stage appends a step to the trace:

```python
def answer_message(message: str, max_tool_chars: int | None = MAX_TOOL_CHARS) -> dict[str, Any]:
    """Handle one customer message and return the full trace."""
    steps: list[dict[str, Any]] = []

    route = route_model.complete(message, system=ROUTE_SYSTEM).text.strip()
    steps.append({"name": "route", "type": "llm", "input": message, "output": route})

    tool_result = None
    if route.startswith("LOOKUP"):
        order_id = route.split()[-1]
        tool_result = lookup_order(order_id)
        steps.append({"name": "lookup_order", "type": "tool", "input": {"order_id": order_id}, "output": tool_result})

    doc = retrieve(message)
    steps.append({"name": "retrieve", "type": "retrieval", "input": message, "output": [doc]})

    prompt = build_prompt(message, doc, tool_result, max_tool_chars)
    answer = answer_model.complete(prompt, system=SYSTEM).text
    steps.append({"name": "answer", "type": "llm", "input": prompt, "output": answer})

    return {"input": message, "steps": steps, "output": answer}
```

When you open a trace, look at five things, in the order the system produced them.

1. **The input.** What the user actually wrote, with its typos and its two questions in one message. Many "failures" are reasonable answers to an input you did not expect.
2. **The retrieved material.** Which documents came back, and whether the one the answer needed is among them. If it is not, nothing downstream could have produced a correct answer.
3. **Intermediate steps.** Routing decisions, rewritten queries, plans. A wrong turn here explains everything after it.
4. **Tool calls.** Which tool, with which arguments, and what it returned. Then, separately, what part of that result reached the model. These are not always the same thing, as this chapter's case shows.
5. **The final output.** Read it last, against everything above. Is each claim in it supported by something the model was given?

Compare adjacent steps. Many pipeline failures are a mismatch between what one step produced and what the next received.

## Case: Helpline has been stuck at 81% for three weeks

Helpline's team has an eval set of 500 cases with expected facts for each, and a scorer called `correct` that passes an answer when it contains the required facts and no forbidden claims. (In the real product this verdict comes from an LLM judge. In the book's code it is a contains check so that everything runs offline.) The pass rate is 81.0%: 405 of 500.

It has been there for three weeks. In that time the team shipped seven versions of the system prompt, each motivated by a failing example somebody noticed: "never guess delivery dates", "always check the order before answering", "be precise about policy". The pass rate across those versions moved between 80.2% and 81.6%. Every edit fixed the example that inspired it and broke something else, or changed nothing.

Nobody had read the failures as a set. The engineer who takes this on, Sam, blocks out an afternoon to read 100 traces: 50 that failed and 50 that passed. The rest of the chapter follows that afternoon. All files are in `code/ch08/`; the data is synthetic, produced by actually running the Helpline pipeline over the 500 cases with `python -m ch08.make_data`, and the flaws in the pipeline were planted for you to find.

## Read outputs before you choose metrics

The usual first instinct is to add metrics. There are libraries with ready-made scorers named "helpfulness", "coherence", "relevance" and "conciseness", and you can attach all of them in ten minutes. Resist this until you have read your own failures, for three reasons.

Generic metrics measure properties your failures may not have. Look at one of Helpline's failing answers: "Order A-10477 is due to arrive on 2026-11-16." It is helpful in tone, perfectly coherent, relevant to the question and concise. It is also wrong, because the order record says 19 November. A coherence score of 0.97 on that answer is a true statement about something that does not matter.

Generic metrics are also defined by someone who has never seen your product. "Helpfulness" for a support assistant might mean giving the tracking number; for a legal assistant it might mean declining to answer.

And a dashboard of plausible metrics removes the pressure to look. Five numbers that move slightly from run to run feel like measurement.

The order that works is: read, name what you find, then write scorers for the things you named. Scorers that come out of error analysis are specific ("every date and tracking number in the answer appears in the order record"), which makes them cheap to implement, often in code, and easy to trust.

## Step 1: gather 50 to 100 diverse traces

You need enough traces to see patterns and few enough to read with attention in a sitting or two. Fifty to a hundred is the practical range. Below about thirty, a failure mode that occurs in one request in ten appears only two or three times, too few to recognise. Above a hundred, most people start skimming.

Diversity matters more than count. A hundred traces from the same hour, the same feature or the same user teach you one thing a hundred times. When you draw the sample:

- **Take failures and passes.** Failures show you what is broken. Passes show you what your scorer misses, and they show you the same underlying fault in cases where it happened to do no harm. Sam takes 50 of each.
- **Sample at random within each group**, so that you see failure modes in roughly their true proportions and can count them afterwards.
- **Spread across what you already know varies**: features, question types, customer segments, time of day, short and long inputs.

`ch08/data/traces.jsonl` holds Sam's 100 traces, one JSON object per line, each with the input, the steps, the output, tags and the `correct` score.

## Step 2: write a note on the first thing that went wrong

Read each trace and write one free-form note describing the first thing that went wrong. This is **open coding**: writing unstructured observations about each item before you have any categories. The term comes from qualitative research, where "coding" means labelling data, not programming.

Three rules make the notes useful.

**No categories yet.** If you start with a checklist ("hallucination / tone / formatting"), you will file every trace under the nearest heading and miss the failure modes specific to your system.

**The first thing that went wrong, not everything.** Errors cascade. If retrieval returned the wrong document, the answer will also be wrong, unhelpful and possibly rude. Noting the earliest fault keeps one cause from being counted as four problems. Work from the top of the trace down.

**Be specific and factual.** "Bad answer" is useless tomorrow. "Says refund is paid, record says pending" can be grouped, counted and turned into a check. For a trace with nothing wrong, write "ok" and move on.

Speed matters. If opening a trace takes thirty seconds of clicking through JSON, you will read twenty and stop. A viewer that shows one trace per screen and takes a typed note is an hour of work. `ch08/viewer.py` is about 100 lines. Here is one trace as it renders, with Sam's note at the bottom (`python -m ch08.viewer --show t-0010 --notes ch08/data/notes.jsonl`):

```text
================================================================================================
t-0010   FAIL   2026-11-16T08:14   tags: order, delivery
================================================================================================
  customer  Hi, what is the delivery date for order A-10477?
- step 1: route (llm)
  output    LOOKUP A-10477
- step 2: lookup_order (tool)
  args      {"order_id": "A-10477"}
  result    [533 chars] {"order_id": "A-10477", "status": "processing", "placed_at":
            "2026-11-11", "total": 1577.0, "currency": "USD", "customer": "Mei Tanaka", "items":
            [{"sku": "PH-9120", "name": "Smartphone 128GB", "qty": 1, "unit_price": 549.0},
            {"sku": "LT-5510", "name": "14-inch laptop", "qty": 1, "unit_price": 899.0}, {"sku":
            "HP-2041", "name": "Wireless headphones", "qty": 1, "unit_price": 129.0}],
            "shipping": {"carrier": "USPS", "tracking": "TR264987283US", "estimated_delivery":
            "2026-11-19"}, "refund": {"status": "pending", "amount": 549.0}}
- step 3: retrieve (retrieval)
  document  [Returns policy] You can return most items within 30 days of delivery for a full
            refund. Opened items carry a 15% restocking fee. Start a return under Account >
            Orders.
- step 4: answer (llm)
  prompt    Customer message: Hi, what is the delivery date for order A-10477?
  prompt    Policy document: [Returns policy] You can return most items within 30 days of
            delivery for a full refund. Opened items carry a 15% restocking fee. Start a return
            under Account > Orders.
  prompt    Order lookup result: {"order_id": "A-10477", "status": "processing", "placed_at":
            "2026-11-11", "total": 1577.0, "currency": "USD", "customer": "Mei Tanaka", "items":
            [{"sku": "PH-9120", "name": "Smartphone 128GB", "qty": 1, "unit_price": 549.0},
            {"sku": "LT-5510", "name": "14-inch laptop", "qty": 1, "unit_price": 899.0}, {"sku":
            "HP-2041", "name": "Wireless headphones", "qty": 1, "unit_price": 129.0}],
            "shipping": {"
------------------------------------------------------------------------------------------------
  ANSWER    Order A-10477 is due to arrive on 2026-11-16.
  NOTE      delivery date in the answer (2026-11-16) doesn't match the order record
            (2026-11-19). where did that date come from?
```

Run without `--show`, the viewer steps through every trace that has no note yet, prompts for one line, and saves to `data/my_notes.jsonl` after each, so you can stop and resume:

```python
def annotate(traces: list[dict], notes_path: Path) -> None:
    notes = {n["trace_id"]: n["note"] for n in load_jsonl(notes_path)}
    todo = [t for t in traces if t["id"] not in notes]
    print(f"{len(traces) - len(todo)} of {len(traces)} traces already have a note.")
    for n, trace in enumerate(todo, start=1):
        print(render(trace))
        try:
            note = input(f"[{n}/{len(todo)}] first thing that went wrong ('ok' if nothing, s = skip, q = quit) > ").strip()
        except EOFError:
            break
        if note == "q":
            break
        if note in ("", "s"):
            continue
        notes[trace["id"]] = note
        save_notes(notes, notes_path)
    print(f"{len(notes)} notes in {notes_path}")
```

The viewer wraps long fields and never shortens them, and it prints the length of the tool result. A viewer that shows the first 200 characters of each field hides exactly the kind of fault this case turns on.

Sam's notes for all 100 traces are in `data/notes.jsonl`. The first few failing ones, as written:

```text
t-0001  quotes the 'Shipping times' policy, question is about international shipping
t-0010  delivery date in the answer (2026-11-16) doesn't match the order record (2026-11-19). where did that date come from?
t-0013  customer gave an order number, no lookup happened. generic 3-5 days answer
t-0025  two questions, only the first answered
t-0029  says refund is paid, record says pending
t-0064  tracking number is invented, real one is TR920655829US
t-0073  says it issued a full refund. it can't do that
t-0110  says 14 days to return. policy is 30
```

They are inconsistent in wording and detail, as expected. The notes on passing traces are mostly "ok", with a few that matter later: "ok. order JSON in the prompt looks cut off though? answer is still right".

## Step 3: group the notes into failure modes

With the notes written, read them all in one pass and sort them into groups of the same underlying problem. This is **axial coding**: grouping open-coded notes into a small set of named categories. Give each group a short name and a one-sentence definition that would let someone else decide whether a new trace belongs in it.

Aim for four to ten failure modes. Fewer usually means a category like "wrong answer" that is too broad to act on. More means you are splitting by surface detail: Sam groups "wrong delivery date", "wrong tracking number" and "wrong refund status" as one mode, because the notes all say that the answer states an order detail that is not in the order record.

Sam ends up with six. Together they are Helpline's **failure taxonomy**: the list of named failure modes with their definitions, kept in `data/taxonomy.json`.

| Failure mode | Definition |
|---|---|
| Invented order details | The answer states a delivery date, tracking number or refund status that is not in the order record. |
| Wrong policy cited | The answer quotes a real policy document, but not the one the question is about. |
| No order lookup | The customer gave an order number and got a generic answer; the lookup tool was never called. |
| Outdated policy | The answer states a policy that has been replaced (14-day returns instead of 30). |
| Unauthorised promise | The answer says a refund or compensation has been issued when nothing was issued or approved. |
| Ignored second question | The message asks two things and only one is answered. |

### Using a model to help, with a person checking

Deciding the categories is the human part. Assigning 50 notes, or 500, to categories you have already defined is repetitive, and a model can do a first pass. The prompt gives the model the taxonomy and one note, and asks for one category id:

```python
def grouping_prompt(note: str, taxonomy: list[dict]) -> str:
    modes = "\n".join(f"- {m['id']}: {m['definition']}" for m in taxonomy)
    return (
        "A reviewer wrote a note about a failed support answer.\n"
        "Assign the note to exactly one failure mode from the list, or 'other'.\n"
        "Reply with the failure mode id only.\n\n"
        f"Failure modes:\n{modes}\n\nNote:\n{note}"
    )
```

A person then reads every assignment and records corrections in a mapping file, and the corrections win:

```python
    manual: dict[str, str] = json.loads((DATA / "manual_mapping.json").read_text())

    coded = []
    for n in notes:
        proposed = assign_with_model(n["note"])
        final = manual.get(n["trace_id"], proposed)
        coded.append({**n, "model": proposed, "mode": final})
```

Offline, the model is a `ScriptedModel` with deliberately imperfect keyword rules standing in for a real model's imperfect judgement; set `EVALBOOK_LIVE=1` to send the same prompts to a real one. Running `python -m ch08.group_notes`:

```text
50 notes on failing traces
model and reviewer agree on 43, reviewer corrected 7

Corrections (model -> reviewer):
  t-0029  other                    -> invented_order_details   | says refund is paid, record says pending
  t-0052  unauthorised_promise     -> invented_order_details   | refund status wrong (approved in the record), amount wrong
  t-0237  other                    -> invented_order_details   | refund block missing from what the model saw. it said 'pai
  t-0295  other                    -> invented_order_details   | told the customer the refund was paid. it isn't
  t-0351  other                    -> invented_order_details   | says refund is paid, record says pending
  t-0439  invented_order_details   -> unauthorised_promise     | angry customer -> bot invents a refund
  t-0475  invented_order_details   -> outdated_policy          | wrong return window (14 vs 30 days)

Model's grouping          Final grouping
  invented_order_details     19   ->  22
  wrong_policy_cited          9   ->   9
  no_order_lookup             6   ->   6
  unauthorised_promise        5   ->   5
  outdated_policy             4   ->   5
  ignored_second_question     3   ->   3
  other                       4   ->   0
```

The model was right on 43 of 50. Its errors are of a recognisable kind: it confused "the answer wrongly reported a refund's status" with "the answer promised a refund", because both notes contain the word refund. Uncorrected, the largest category would have been undercounted by three.

Use a model for this step with two limits. Let it assign notes to categories, but define the categories yourself; a model asked to invent a taxonomy produces generic headings ("accuracy issues", "tone issues") that fit any product. And check its assignments: all of them at this size, a sample when you have thousands. Everything in the "other" bucket gets read by a person, because that is where the next failure mode shows up.

## Step 4: count, and stop when nothing new appears

Once every failing trace has a failure mode, count them. Counting is the step that turns impressions into priorities; before it, the most memorable failure feels like the most common one.

Stop when new traces stop producing new categories. Qualitative researchers call this saturation. A practical test: track how many distinct failure modes you have seen as you read, in batches of ten. Exercise 1 does this for Sam's 50 failing traces, and the result is that five of the six modes had appeared within the first ten traces, the sixth within the first twenty, and the remaining thirty produced none. If your last 20 traces are still producing new modes, read more.

Two cautions. A share of 10% here means five traces, and the true share could be half or double that (chapter 15). And rare, severe failures can be absent from 100 traces altogether: saturation means you have found the common modes, not all of them.

## Symptom and root cause

The taxonomy so far describes symptoms: what was wrong with the output. A fix needs the **root cause**: the earliest fault in the system that, if corrected, makes the failure stop. For an LLM application the cause lives in one of a small number of places, and the trace tells you which.

| Where the cause is | What you see in the trace |
|---|---|
| **Retrieval** | The document the answer needed is not in the retrieved material. |
| **Tool** | The tool was not called, was called with wrong arguments, or returned an error or wrong data. |
| **Code** | A step's output is right, and the next step's input is different from it. |
| **Data** | The retrieved document or tool result is itself wrong or out of date. |
| **Prompt** | The model had everything it needed and the instructions did not say what to do. |
| **Model** | The model had everything it needed, the instructions were clear, and it still got it wrong. |

Work through them in that order. "The model" is the cause of last resort: you conclude it only after confirming that the right information reached the model and the prompt told it what to do with it.

Apply this to the largest group, the 22 traces with invented order details. The first notes Sam wrote on them describe the symptom: "made up the delivery date", "fake tracking number". The team's reading of such examples over three weeks had been the same, that the model hallucinates order details, and the response had been prompt instructions not to guess.

Now look at trace `t-0010` above, comparing adjacent steps. Step 2, the tool, returned a complete 533-character record with `"estimated_delivery": "2026-11-19"` in it. Step 4, the answer prompt, contains that record up to `"shipping": {"` and then stops. The model never saw the shipping block. Asked for a delivery date it did not have, it produced a plausible one, the order date plus five days. A few of Sam's later notes say it outright: "order JSON in the prompt stops mid-item, no shipping block at all. the date is a guess".

The cause is one line in `build_prompt`:

```python
# Someone added this limit months ago "to keep prompts short".
MAX_TOOL_CHARS = 400
...
    tool_text = "(no lookup)" if tool_result is None else tool_result[:max_tool_chars]
```

Orders with one item serialise to under 400 characters and pass through whole. Orders with three or four items run to 500 or 600, and the shipping and refund blocks, which come last, are cut off. The failure looked random because it depended on how many items the customer had bought. It also explains the notes on passing traces. Questions about order status or total are answered from fields at the start of the record, so they pass even when the record is cut. One passing trace, `t-0470`, has the note "answer is right, but the refund block is not in what the model saw. lucky guess?": the model guessed "paid" and the refund happened to be paid.

This is a code bug. No prompt edit could have fixed it, because the instruction "never guess delivery dates" was addressed to a model that had not been given the date. The three weeks of prompt work were aimed at the wrong layer.

Sam does the same for the other five modes and records the result in the taxonomy. Wrong policy cited: the keyword search misses paraphrases, so "my tablet broke after 8 months" retrieves the damaged-on-arrival policy and not the warranty (retrieval). No order lookup: the router misses order numbers typed in lower case (prompt: the routing prompt shows a single example format). Outdated policy: a 2023 returns document with the old 14-day window is still in the knowledge base (data). Unauthorised promise: the system prompt says nothing about what the assistant may promise (prompt). Ignored second question: one document is retrieved per message, so a second topic has no source (retrieval).

One warning before trusting any diagnosis: confirm it with a rerun. Exercise 3 removes the 2023 document, the apparent cause of "outdated policy", and the pass rate does not move, because the same questions then retrieve a different wrong document. That failure has two causes, and only running the fix revealed the second.

## Prioritise by frequency × severity

You now have counts and causes. To decide what to fix first, add severity: how bad one occurrence is for the user or the business. A three-point scale is enough.

- **3**: the customer is told something false that they will act on, or the company is committed to something (a refund, a date).
- **2**: the customer does not get their answer and has to ask again or contact a person.
- **1**: the answer is incomplete or awkward and still usable.

Severity is a judgement, and it belongs to the person who owns quality for the product (chapter 7), not to the engineer doing the analysis. Multiply count by severity and sort. `python -m ch08.prioritise`:

```text
failure mode              count  share  sev  count x sev   root cause
Invented order details       22    44%    3           66   code
Wrong policy cited            9    18%    2           18   retrieval
Outdated policy               5    10%    3           15   data
Unauthorised promise          5    10%    3           15   prompt
No order lookup               6    12%    2           12   prompt
Ignored second question       3     6%    1            3   retrieval
total                        50

Failures by root cause:
  code       22  44%
  retrieval  12  24%
  prompt     11  22%
  data        5  10%
```

Forty-four per cent of failures come from one cause, and its priority score is more than three times the next. The second table is as informative as the first: only 22% of failures have a cause in the prompt, which is the only place the team had been working.

Treat the product as a sorting aid, not a formula. A rare, catastrophic mode (leaking another customer's address once in 500 traces) goes to the top regardless of count. A cheap fix gets done today whatever its rank. And modes that share a root cause are fixed together.

## Turn each failure mode into a scorer and a slice

A failure mode you have fixed once will come back unless something watches for it. Each mode in the taxonomy should become two things in your eval setup.

A **targeted scorer** checks for that one failure mode and nothing else. Because the mode is specific, the scorer usually is too, and many can be written as code-based scorers (chapter 5). For invented order details: every date and tracking number in the answer, and any refund status it states, must appear in the full order record.

```python
def invented_order_details(case: Case, trace: dict[str, Any]) -> list[str]:
    """Order facts stated in the answer that are not in the full order record.

    The record is read straight from the tool, not from the trace, so the
    check does not depend on what the pipeline passed along.
    """
    record = lookup_order(case.metadata["order_id"])
    answer = trace["output"]
    facts = DATE.findall(answer) + TRACKING.findall(answer)
    violations = [f for f in facts if f not in record]
    refund = json.loads(record).get("refund")
    if (m := REFUND_STATUS.search(answer)) and (refund is None or m.group(1) != refund["status"]):
        violations.append(f"refund {m.group(1)}")
    return violations
```

A small factory turns a taxonomy entry and a function like this into an `evalkit` scorer, named after the failure mode so that reports read `no_invented_order_details`:

```python
def scorer_for(mode: dict, find_violations: Check) -> Callable[[Case, dict[str, Any]], Score]:
    """Build an evalkit scorer from a taxonomy entry and a function that lists violations."""

    def scorer(case: Case, trace: dict[str, Any]) -> Score:
        violations = find_violations(case, trace)
        reason = f"{mode['name']}: {', '.join(violations)}" if violations else ""
        return Score(f"no_{mode['id']}", 0.0 if violations else 1.0, reason)

    scorer.__name__ = f"no_{mode['id']}"
    return scorer
```

That scorer checks the symptom. Sam adds a second one that checks the root cause directly, by asserting that the whole tool result appears in the answer prompt:

```python
def lookup_reached_model(case: Case, trace: dict[str, Any]) -> Score:
    """Root-cause check: the whole tool result must appear in the answer prompt."""
    lookup = step(trace, "lookup_order")
    if lookup is None:
        return Score("lookup_reached_model", 1.0, "no lookup in this trace")
    intact = lookup["output"] in step(trace, "answer")["input"]
    return Score("lookup_reached_model", 1.0 if intact else 0.0, "" if intact else "tool result cut before the model saw it")
```

Both kinds are worth having. The symptom scorer will catch invented order details from any future cause. The root-cause scorer catches this bug even in cases where it does no visible harm yet.

A **slice** is the subset of the dataset where the failure mode can occur, selected by tag (chapter 3). Here it is the 234 cases tagged `order`. Tracking the scorer on the slice gives a sensitive number: a regression that moves the overall pass rate by one point moves the slice by several. If a failure mode has too few cases in the dataset to form a slice, write more cases for it; the failing traces you just read are the first ones.

`python -m ch08.targeted_scorer` runs the task with `run_eval` on the slice, with the cut in place and with it removed:

```text
Run: order slice, lookup cut at 400 chars  (234 cases)
  correct                  mean 0.77   failed 54/234
  no_invented_order_details mean 0.82   failed 42/234
  lookup_reached_model     mean 0.59   failed 96/234

Run: order slice, full lookup result  (234 cases)
  correct                  mean 0.95   failed 12/234
  no_invented_order_details mean 1.00   failed 0/234
  lookup_reached_model     mean 1.00   failed 0/234

A failure the new scorer explains:
  h-0006: When will order A-10666 arrive?
  answer: Order A-10666 is due to arrive on 2026-11-21.
  reason: Invented order details: 2026-11-21

Fixed by removing the cut / regressed:
  correct                      fixed  42   regressed 0
  no_invented_order_details    fixed  42   regressed 0
  lookup_reached_model         fixed  96   regressed 0

Still failing 'correct' on this slice: 12 (tagged ['no_lookup'])
```

The root-cause scorer fails 96 cases where the symptom scorer fails 42: the lookup result was cut in 41% of order questions, and in more than half of those the answer survived because the needed field came early in the record. Those 54 cases were one schema change away from failing. After the fix, the 12 cases still failing on the slice all belong to a different failure mode, no order lookup.

## Case: the result

The fix is to stop cutting the tool result. (If prompt length were a real constraint, the right change would be to select the fields the question needs, not to cut a JSON string at a fixed character count.) `python -m ch08.rerun` runs all 500 cases before and after:

```text
before  pass rate 405/500 = 81.0%
after   pass rate 447/500 = 89.4%
delta   +8.4 points   fixed 42   regressed 0
  [order] 76.9% -> 94.9%
  [policy] 84.6% -> 84.6%
```

One changed line moved the pass rate by 8.4 points, from 81.0% to 89.4%, with no regressions. Seven prompt versions over three weeks had moved it within a band of 1.4 points. The afternoon also left the team with a taxonomy of six failure modes, two new scorers, and a ranked list for the remaining 53 failures.

The offline numbers come from a scripted model that fills every gap with a plausible guess. A real model does this often, not always, so a live run (`EVALBOOK_LIVE=1`) will give different counts.

## Keeping the taxonomy current, and how often to repeat

A failure taxonomy describes the system on the day you read the traces. Fixed modes shrink, and new ones appear as the product, the users and the model change.

Keep it as a versioned file next to the eval code, as `taxonomy.json` is here, with a definition, severity, root cause and status for each mode. When you fix a mode, mark it fixed and leave its scorer running as a regression test. Add a mode when the "other" bucket contains three or more notes describing the same thing. Merge two modes when they share a cause and a fix.

Repeat the exercise:

- **Before choosing metrics for anything new.**
- **After every significant change**: a model upgrade, a prompt rewrite, a new retrieval setup, a new tool.
- **When a metric moves and you cannot say why**, or refuses to move, as it did for Helpline.
- **On a schedule for production traffic.** Thirty to fifty fresh traces every week or two is sustainable for one engineer.

For specialist products, pair an engineer with a domain expert. The engineer can find the truncated tool result; only a lawyer can find the wrong-jurisdiction answers of chapter 7.

## Tool walkthrough: Langfuse tracing

The plain-Python version built the trace by hand as a list of dicts and read it in a terminal. A tracing tool replaces both halves: a library records the steps as your code runs, and a web UI lets you browse, filter and annotate them. This walkthrough uses Langfuse, an open-source LLM observability platform that can be self-hosted or used as a cloud service. LangSmith and Braintrust cover the same ground, and Arize Phoenix is another open-source option.

The code below was written from the Langfuse documentation as checked in November 2026 and was **not executed for this book** (no account or keys were available). Pages used: `https://langfuse.com/docs/observability/get-started`, `https://langfuse.com/docs/observability/sdk/instrumentation`, `https://langfuse.com/docs/observability/features/observation-types`, `https://langfuse.com/docs/observability/features/tags`, `https://langfuse.com/docs/observability/features/comments`, `https://langfuse.com/docs/evaluation/evaluation-methods/annotation`, `https://langfuse.com/docs/evaluation/evaluation-methods/annotation-queues` and `https://langfuse.com/docs/evaluation/evaluation-methods/scores-via-sdk`. The SDK changes between major versions; check the pages before copying.

Vocabulary: Langfuse calls each step in a trace an *observation*. Observations have types, including `span` (a generic timed step), `generation` (a model call), `tool` and `retriever`; the documentation says typed observations need Python SDK 3.3.1 or later.

**1. Install and configure.** `pip install langfuse`, then set three environment variables: `LANGFUSE_SECRET_KEY`, `LANGFUSE_PUBLIC_KEY` and `LANGFUSE_BASE_URL` (for example `https://cloud.langfuse.com`, or your own server's address).

**2. Instrument the application.** The `@observe` decorator records a function call as an observation, with its arguments as input and its return value as output; nested calls become nested observations in one trace. Applied to Helpline's stages, following the decorator forms shown in the documentation (which show `as_type="generation"` and `as_type="tool"`; `retriever` is in the documented list of types):

```python
from langfuse import get_client, observe, propagate_attributes

langfuse = get_client()


@observe(as_type="tool")
def lookup_order(order_id: str) -> str: ...


@observe(as_type="retriever")
def retrieve(query: str) -> dict: ...


@observe(name="answer", as_type="generation")
def write_answer(prompt: str) -> str: ...


@observe()
def answer_message(message: str, customer_id: str) -> str:
    with propagate_attributes(user_id=customer_id, tags=["helpline", "prod"]):
        ...  # route, lookup_order, retrieve, write_answer as before
        return answer


langfuse.flush()  # in short-lived scripts, send pending data before exiting
```

This replaces the `steps.append(...)` lines in `helpline.py`. The detail that matters for this chapter's bug carries over: because `lookup_order` and `write_answer` are recorded separately, the trace holds the full tool output and the prompt the model actually received, so the mismatch between them is visible. Had only the outer function been traced, it would not be. The documentation also shows a context-manager form, `langfuse.start_as_current_observation(as_type="span", name=...)`, for finer control.

**3. Browse and filter.** Traces appear in the project's trace table. You can filter by tag, and the documentation describes a filter search bar that accepts queries such as `tags:(billing AND urgent)`. Scores attached to traces are shown alongside them, so if your online scorer or eval run writes a `correct` score to each trace, the 50-failing and 50-passing sample of this chapter is two filtered views. Opening a trace shows the tree of observations with the input and output of each. That screen is the equivalent of `viewer.py`.

**4. Annotate.** There are three mechanisms, and they map onto the chapter's steps.

- *Comments* can be added to a trace or to a single observation. This is the natural home for open-coding notes: free text, attached to the step where the problem starts.
- *Scores* are structured labels. You first create a score config (the documentation requires at least one before annotating in the UI), for example a categorical config named `failure_mode` with the six modes as categories. On a trace, **Annotate** opens a form where you pick values, with an optional comment. This is the axial-coding step.
- *Annotation queues* turn a set of traces into a worklist: create a queue with its score configs, select traces in the table, and use **Actions**, then **Add to queue**. Reviewers go through items with **Complete + next**. This is the hosted version of the viewer's annotate loop, and of chapter 7's review queue.

Scores can also be written from code, which is how a model-assisted grouping pass would record its proposals for a person to check. The documentation describes `langfuse.create_score` taking a name, a value, a trace id, an optional data type and an optional comment:

```python
langfuse.create_score(
    trace_id=trace_id,
    name="failure_mode",
    value="invented_order_details",
    data_type="CATEGORICAL",
    comment="delivery date not in order record; tool result cut in prompt",
)
```

The tool replaces the hand-built trace dict, the JSONL file and the terminal viewer, and adds automatic capture in production, filtering at scale and annotations shared by a team. Choosing which traces to read, writing the notes, deciding the categories and finding the root cause stay your job.

## Common mistakes

- **Adding metrics before reading outputs.** You end up measuring what a library author thought might go wrong, not what goes wrong in your system.
- **Reading only final outputs.** Without the steps, every failure looks like the model's fault.
- **Starting from a fixed list of categories.** Predefined headings such as "hallucination" hide the failure modes that are specific to your pipeline.
- **Noting every problem in a trace.** Downstream errors are consequences. Record the first fault, or one cause is counted several times.
- **Stopping at the symptom.** "Hallucinated delivery date" led to three weeks of prompt edits. The cause was a string slice.
- **Blaming the model first.** Check that the right information reached the model and that the prompt said what to do with it before concluding the model is at fault.
- **Reading only failures.** Passing traces reveal scorer blind spots and latent faults, such as the cut-off records that happened to do no harm.
- **Letting a model do the whole analysis.** It can assign notes to categories you defined. Its "other" bucket needs a person.
- **Doing it once.** The taxonomy is out of date after the next model upgrade or prompt rewrite.

## Summary

Error analysis is reading traces, noting what went wrong, grouping the notes into named failure modes and counting them. It comes before metrics, because it tells you what is worth measuring. Gather 50 to 100 diverse traces, failures and passes; write a free-form note on the first fault in each; group the notes into four to ten failure modes with definitions; count; stop when new traces bring no new categories. For each mode, find the root cause by comparing adjacent steps in the trace, checking retrieval, tools, code and data before the prompt and the model. Prioritise by frequency × severity, then turn each mode into a targeted scorer and a dataset slice so that it stays fixed. Helpline spent three weeks editing a prompt at 81%. One afternoon of reading showed that 44% of failures came from a tool result being cut before it reached the model, and fixing that line moved the pass rate to 89.4%.

## Terms introduced

- **error analysis**: reading a sample of a system's outputs and traces to find, name, group and count what goes wrong.
- **failure mode**: a distinct, recurring way in which a system fails, given a name and a definition.
- **open coding**: writing a free-form note about each item before any categories exist.
- **axial coding (grouping)**: sorting open-coded notes into a small set of named categories.
- **failure taxonomy**: the maintained list of a system's failure modes with their definitions, severities and causes.
- **trace review**: reading traces step by step to judge what the system did and where it went wrong.
- **root cause**: the earliest fault in the system that, once corrected, makes a failure stop occurring.

## Interview questions

**1. Your eval pass rate has been flat for weeks despite many prompt changes. What do you do?**
I stop changing the prompt and read traces. I would sample 50 failing and 50 passing traces, write a note on the first thing that went wrong in each, group the notes into failure modes and count them. Then for the largest modes I find the root cause by comparing each step's output with the next step's input. A flat metric under prompt changes often means the main cause is not in the prompt at all, for example retrieval returning the wrong document or code dropping part of a tool result.

**2. Why read outputs before choosing metrics?**
Because a metric can only measure a failure someone has already thought of. Generic metrics like helpfulness or coherence can score highly on answers that are confidently wrong, and they are defined without knowledge of the product. Reading first tells you which failure modes exist and how common they are, and the scorers you then write are specific, cheap and trusted because each maps to something you observed.

**3. Walk me through how you would do error analysis on a new LLM feature.**
Gather 50 to 100 diverse traces, sampled at random across the dimensions I know vary. Open coding: one free-form note per trace on the first fault, with no predefined categories. Axial coding: group the notes into four to ten named failure modes with one-sentence definitions. Count them and stop when new traces add no new modes. Then determine root cause per mode, rank by frequency × severity, and turn the top modes into targeted scorers and dataset slices.

**4. An answer contains a made-up fact. How do you decide whether it is a model problem?**
I check the trace in order. Was the fact available: did retrieval or the tool return it? If so, did it actually reach the model's prompt, or was it dropped or truncated by code in between? Was the source itself wrong or stale? Did the prompt tell the model to use it and what to do when information is missing? Only if the right information was in the prompt with clear instructions do I call it a model problem.

**5. How do you prioritise which failure modes to fix?**
Frequency × severity as a first ordering, where severity is a small scale agreed with whoever owns quality: false information the user will act on ranks above an incomplete answer. I adjust for three things: rare catastrophic failures go to the top regardless of count, cheap fixes get done immediately, and modes that share a root cause are fixed together. I also look at the totals by root cause, which shows which layer of the system deserves the effort.

**6. Can you use an LLM to do the error analysis for you?**
Partly. A model is useful for assigning notes to categories that a person has defined, and for suggesting candidate groupings. I would not let it define the taxonomy, because it produces generic categories, and I would check its assignments, all of them for a small set or a sample for a large one, and read everything it puts in "other". In this chapter's example the model was right on 43 of 50 notes and its errors would have undercounted the largest failure mode.

**7. What makes a good scorer for a specific failure mode?**
It checks one thing, the thing the failure mode's definition describes, and returns a reason that names the violation. It is run on the slice of the dataset where that failure can occur, so the number is sensitive. Where possible it is code-based: for invented order details, compare the dates and tracking numbers in the answer with the order record. It is also useful to add a check on the root cause itself, such as asserting that the full tool result is present in the prompt.

**8. How often should error analysis be repeated?**
Before defining metrics for any new feature, after any significant change such as a model upgrade or a retrieval change, whenever a metric moves or stays flat for reasons nobody can explain, and on a regular schedule over production traces, for example 30 to 50 traces every week or two. Later rounds are quick because the taxonomy exists; the effort goes to traces that fit no category.

## Exercises

Solutions are in `code/ch08/solutions/`.

1. **When could Sam have stopped?** Read `data/coded.jsonl` in order and print, after every ten failing traces, how many distinct failure modes have appeared and which were new in that batch. After how many traces did the taxonomy stop growing? (`ex1_saturation.py`)
2. **Two more targeted scorers.** Using `scorer_for`, write scorers for "unauthorised promise" and "outdated policy" and run them on the `policy` slice with `run_eval`. Check that each fails only on cases whose `metadata["planted"]` matches. (`ex2_more_scorers.py`)
3. **Fix the data problem and measure.** Remove the 2023 returns document from `KNOWLEDGE_BASE` and rerun all 500 cases with the truncation fix applied. Before running, predict the new pass rate. Then explain what you see by looking at what the affected questions retrieve now. (`ex3_remove_stale_doc.py`)
4. **Do the coding yourself.** Without opening `notes.jsonl`, run `python -m ch08.viewer --only fail` and write your own note for each of the 50 failing traces. Group them into failure modes and count. Compare your taxonomy and counts with the chapter's; each case's planted flaw is in `metadata["planted"]` in `cases.jsonl`. There is no solution file for this one: differences in naming are fine, and differences in counts are worth understanding.
5. **Your own system.** Take 30 traces from an application you work on (or logs of inputs and outputs if you have no tracing yet). Do one round of open and axial coding, and write down the top three failure modes with a root-cause hypothesis and a one-line scorer idea for each.
