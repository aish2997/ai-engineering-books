# Chapter 13: Background agents and internal agents for business teams

## What you will learn

- What a background agent is and the four things that start one: a webhook, a queue message, a schedule and a file landing.
- The standard shape (trigger, queue, worker, result posted somewhere) and why the queue sits in the middle.
- How to run an agent with no user to ask: completion criteria checked by code, a budget, and a failure report that always arrives.
- How to deduplicate events and limit concurrency so that retries and bursts do not cause double work.
- How to choose where the output goes, and why a draft for review is the right first version of an internal agent.
- How to find a task worth automating for a business team, measure adoption and time saved, and work in the forward-deployed way.

Every agent so far in this book has had a person on the other end of a conversation. Many of the agents that companies run have no chat window at all. Something happens in another system, an agent does a piece of work, and the result appears where the team already looks: a ticket, a pull request, a message in a channel. Nobody typed a prompt and nobody is watching it work.

A **background agent** is an agent that is started by an event, not by a person's message, runs without anyone watching, and delivers its result to another system. This chapter builds one for Kvartal, the company in this book that does search and question answering over earnings calls and financial filings. Kvartal's finance operations team writes an internal summary of every new filing from the companies they cover. The agent will do the first draft.

All code is in `code/ch13/`. The core uses only the standard library and the book's `agentkit` loop from chapter 2. The model is scripted (`ch13/filing_agent.py`): a function stands in for the model, finds figures in the filing text with regular expressions, and makes three deliberate mistakes described below. A live model would read the tables itself and would make different mistakes on different filings; the controls are the same. The six companies and their figures are invented.

## The shape: trigger, queue, worker, result

A **trigger** is whatever starts a run. There are four common ones.

- A **webhook**: an HTTP request that another system sends to your URL when something happens there. "A filing was published" arrives as a POST with a JSON body. You do not poll; the sender calls you.
- A **queue message**: another service of your own puts a message on a queue ("ticket 8841 was created") and the agent consumes it.
- A **schedule**: a timer fires every night at 02:00 or every Monday morning. There is no event, only the clock.
- A **file landing**: a file appears in a folder or a storage bucket. In practice this is delivered either as a storage event or by scanning the folder on a short schedule.

A system built this way is **event-driven**: work starts because something happened, and each piece of work is described by a small record of what happened. An event for Kvartal looks like this:

```json
{"event_id": "evt_001", "type": "filing.published", "filing_id": "HRB-2026Q3",
 "company": "Halden Robotics", "file": "HRB-2026Q3.txt", "received_at": "2026-10-29T06:02"}
```

The four triggers should all end in the same place: a job on a queue. A **job queue** is a durable list of work waiting to be done. A **worker** is a process that takes one job from the queue, does it, records the outcome and takes the next. The shape is:

```text
trigger  ->  enqueue (validate, deduplicate)  ->  job queue  ->  worker runs the agent  ->  result posted
```

The queue is there for three reasons, and all three come from how agents behave.

1. **Agent runs are slow.** A run takes tens of seconds to minutes. A webhook sender expects an answer within a few seconds and will treat silence as failure and send again. So the receiver's whole job is to store the event and answer; the agent runs later.
2. **Agent runs fail halfway.** The model API times out, the worker is restarted by a deploy. If the job is on a queue, it is still there afterwards and can be retried. If it lived only in the memory of the web process, it is gone.
3. **Events come in bursts.** On an earnings day forty filings arrive within an hour. The queue absorbs the burst, and you choose how many run at once.

`ch13/jobs.py` implements the queue on SQLite, which ships with Python. One table holds the events seen, one holds the jobs with a status (`queued`, `running`, `done`, `dead`), an attempt count and an outcome. In production the same roles are played by a managed queue or a jobs table in your main database; the operations are the same four: `enqueue`, `claim`, `finish` and `crashed`.

## Deduplication and concurrency

### The same event arrives twice

Webhook senders retry when they do not get a quick success response, so you will receive some events more than once. Queues give the same guarantee: most deliver each message *at least* once. If the agent runs on every delivery, the analysts get two drafts for one filing, and you pay for both.

**Deduplication** means recognising that a piece of work has already been accepted and not accepting it again. There are two levels, and you usually need both.

- **By event ID.** The sender gives every event an ID, and a redelivery carries the same one. Store IDs you have seen; drop repeats.
- **By content.** Different events can describe the same work. The provider sends `filing.published` and, four minutes later, `filing.updated` with no actual change. The IDs differ. The key that matters is what the job would process: the filing's ID plus a hash of its bytes.

```python
def content_key(event: dict[str, Any]) -> str:
    """Same filing, same bytes -> same key, whatever the event was called."""
    digest = hashlib.sha256((DATA / "filings" / event["file"]).read_bytes()).hexdigest()[:12]
    return f"{event['filing_id']}:{digest}"
```

`enqueue` checks both inside one database transaction, and the jobs table has a `UNIQUE` constraint on the key, so two receivers handling the same event at the same moment cannot both insert it. An amended filing has different bytes, so it gets a different key and a new job, which is what you want.

Deduplication at the door does not cover everything. A worker can crash after posting the result and before marking the job done; the retry posts again. So the delivery step should also be safe to repeat, which this chapter's notifier handles with a "sent" marker per message. Chapter 10 covers the general technique, idempotency keys.

### How many run at once

A **concurrency limit** caps the number of jobs in flight. You need one because every running agent is making model calls against a rate limit you share with the rest of the product, and often calling internal systems that were sized for people clicking, not for forty parallel readers.

Two workers must never take the same job. `claim` selects the oldest queued job and marks it `running` inside a transaction that holds the database's write lock, so the read and the update are one atomic step. The concurrency limit is then simply the number of worker threads or processes.

```text
$ python -m ch13.concurrency
workers=1: 12 jobs done, peak in flight 1, each run once: True, about 0.7s
workers=3: 12 jobs done, peak in flight 3, each run once: True, about 0.2s
```

(The handler here sleeps for 50 milliseconds in place of an agent run; the timings are from the machine the book was written on.) A global limit is the minimum. Real systems add limits per key, for example one job at a time per company so that an original filing and its amendment are processed in order, and one per customer so that one tenant's burst does not starve the others.

## No user to ask

In a chat, an agent that is unsure can ask, and an agent that goes wrong is noticed by the person reading. A background agent has neither. Three things replace the user.

### Completion criteria, checked by code

Completion criteria, introduced in chapter 5, are the conditions that must be true for the task to count as done. With nobody to say "that's what I wanted", they have to be written down and checked by code. The model's own statement that it has finished is not a check.

The Kvartal agent has five tools, all bound to the one filing in its job: `list_sections`, `read_section`, `record_figure`, `submit_draft` and `report_problem`. It cannot read other filings or write anywhere else, which is least privilege applied to a job (chapter 15). The criteria live inside two of the tools. `record_figure` accepts a figure only with a quote that appears verbatim in the filing, and sanity-checks revenue against the prior-year figure in Kvartal's own metrics store. `submit_draft` accepts a summary only if all five required figures are recorded, they are consistent, and the summary states each one:

```python
def submit_draft(self, summary: str) -> str:
    problems = [f"{n} is not recorded" for n in REQUIRED if n not in self.figures]
    f = {n: v["value"] for n, v in self.figures.items()}
    if not problems:
        if not abs(f["gross_profit"]) <= f["revenue"] or not abs(f["net_income"]) <= f["revenue"]:
            problems.append("gross profit and net income cannot exceed revenue; check units")
        problems += [f"the summary does not state {n} ({fmt(v)})" for n, v in f.items() if fmt(v) not in summary]
        ...
    if problems:
        raise ToolError("draft not accepted: " + "; ".join(problems))
    self.draft = summary
    return "draft accepted and sent for review"
```

A rejected draft comes back to the model as an error it can read and fix, as in chapter 3. A draft exists only if this function accepted it. The growth rate and the gross margin are computed by the tool and returned in its result, so the model copies arithmetic and does not perform it.

Here is one filing, step by step. Brightwater Foods reports in thousands of dollars, and the scripted model's first mistake is to copy the number as printed:

```text
$ python -m ch13.one_filing
task: Summarise filing BWF-2026Q3 (Brightwater Foods).
   1  list_sections()
       -> ["header", "income_statement", "highlights", "outlook"]
   2  read_section(name='header')
       -> Brightwater Foods Corporation Form 10-Q for the quarterly period ended September 30, 2026 (Q3 2026) (in thousands o...
   3  read_section(name='income_statement')
       -> Q3 2026 Q3 2025 Net sales 1,284,300 1,190,200 Cost of goods sold 911,900 856,900 Gross profit 372,400 333,300 Marke...
   4! record_figure(name='revenue', value=1284300.0, quote='Net sales                            1,284,300   1,190,200')
       -> error: revenue 1,284,300.0 is 1,079x the prior-year quarter (1,190.2, in $ millions). Check the units stated in the...
   5  record_figure(name='revenue', value=1284.3, quote='Net sales                            1,284,300   1,190,200')
       -> recorded revenue = 1,284.30. Prior-year quarter 1,190.2; change +7.9%.
   6  record_figure(name='gross_profit', value=372.4, quote='Gross profit                           372,400     333,300')
       -> recorded gross_profit = 372.40. Gross margin 29.0%.
   ...
  11  submit_draft(summary='Brightwater Foods Corporation, Q3 2026. Revenue was $1,284.3M (+7.9% year on year). Gross profit was $372.4M, a gross margin of 29.0%. Operating income was $96.3M and net income $61.9M; diluted EPS was $0.48. Volume growth of 4.1% in chilled ready meals offset a decline in frozen desserts.')
       -> draft accepted and sent for review
final: Draft submitted for review.
stop: final | model calls: 9 | tool calls: 11 | tokens in/out: 6779/296
```

At step 4 nobody was there to notice that revenue of $1.28 trillion is absurd for a food company. The check against the prior year noticed, said what to look at, and the agent corrected itself at step 5. An external check like this is worth more than any instruction to "be careful with units".

### A budget

A chat user gets bored and closes the window. A background agent that loops will keep looping, and at night nobody sees the bill. Every job needs a budget: a hard limit on steps, tokens, money or time, enforced by the loop. Here it is `MAX_STEPS = 14` tool calls, passed to `run_agent`. Choose the number from data: successful runs in this chapter take 10 or 11 calls, so 14 leaves room for one recovery and stops a runaway early.

### A failure report that always arrives

The worst outcome for a background agent is silence. If a job disappears, the analyst assumes no filing came in. So the worker's contract is that every job ends with exactly one message in the outbox, whatever happened. From `ch13/worker.py`:

```python
if job.draft:  # the completion check passed inside submit_draft
    return {**base, "kind": "draft", "status": "awaiting_review", "text": job.draft, "figures": job.figures}
if job.problem:
    return {**base, "kind": "needs_human", "text": job.problem, "figures": job.figures}
reason = (f"stopped after {len(run.steps)} tool calls without an accepted draft (budget {MAX_STEPS})"
          if run.stop_reason == "max_steps" else "the agent finished without submitting a draft")
return {**base, "kind": "failed", "text": reason, "figures": job.figures}
```

There are three outcomes, and a fourth outside the agent. `draft` means the criteria passed. `needs_human` means the agent itself decided it could not finish and said why, through `report_problem`; the system prompt tells it to do this when a figure is not stated, in place of estimating. `failed` means the budget ran out or the run ended without a draft. And if the worker itself crashes (a bug, an outage), `work_one` puts the job back on the queue up to three times, then marks it `dead` and posts a failure message. A job that failed three times in the same way will fail a fourth; a **dead-letter state** stops the retries and puts the job in front of a person.

Distinguish the two kinds of failure when you decide what to retry. A timeout from the model API is worth retrying. An agent that ran out of budget on a confusing filing will do the same again, so that result is final and goes to a person.

## Case: Kvartal's filing agent

The finance operations team has six analysts. When a covered company files, one of them reads the filing, pulls out revenue, gross profit, operating income, net income and diluted earnings per share, and writes a short internal summary. On a busy morning, summaries are late.

`python -m ch13.run_events` replays one morning: nine events from the filings provider, for six companies.

```text
$ python -m ch13.run_events
events received
  evt_001  filing.published HRB-2026Q3.txt     queued            job 1
  evt_002  filing.published BWF-2026Q3.txt     queued            job 2
  evt_002  filing.published BWF-2026Q3.txt     duplicate_event   -
  evt_003  filing.published TSS-2026Q3.txt     queued            job 3
  evt_004  filing.published OCH-2026Q3.txt     queued            job 4
  evt_005  filing.published CTL-2026Q3.txt     queued            job 5
  evt_006  filing.published MRP-2026Q3.txt     queued            job 6
  evt_007  filing.updated   MRP-2026Q3.txt     duplicate_content job 6
  evt_008  filing.updated   MRP-2026Q3-A.txt   queued            job 7

queue: {'queued': 7}

job  filing       outcome      tool calls   tokens
1    HRB-2026Q3   draft                10    6,000
2    BWF-2026Q3   draft                11    7,075
3    TSS-2026Q3   draft                10    5,996
4    OCH-2026Q3   needs_human           4    2,929
5    CTL-2026Q3   failed               14   10,868
6    MRP-2026Q3   draft                10    5,857
7    MRP-2026Q3   draft                10    5,995

queue: {'done': 7}; outbox: 7 messages
```

Nine events became seven jobs. `evt_002` was delivered twice with the same ID. `evt_007` had a new ID and the same file as `evt_006`, so the content key caught it. `evt_008` carried an amended filing with corrected earnings, which has different content and correctly became job 7 (exercise 3 makes its message say what changed). Token counts come from the scripted model's estimate of four characters per token and are illustrations.

Seven jobs produced seven messages. Three of them:

```text
[#finops-filings] DRAFT FOR REVIEW: Brightwater Foods (BWF-2026Q3, BWF-2026Q3.txt)
  Brightwater Foods Corporation, Q3 2026. Revenue was $1,284.3M (+7.9% year on year). Gross profit was $372.4M, a gross margin of 29.0%. Operating income was $96.3M and net income $61.9M; diluted EPS was $0.48. Volume growth of 4.1% in chilled ready meals offset a decline in frozen desserts.
  revenue            1,284.3   source: "Net sales 1,284,300 1,190,200"
  gross_profit         372.4   source: "Gross profit 372,400 333,300"
  operating_income      96.3   source: "Operating income 96,300 74,800"
  net_income            61.9   source: "Net income 61,900 47,300"
  diluted_eps           0.48   source: "Diluted earnings per share 0.48 0.37"
  Approve, edit or reject in the review queue. Nothing is published until you do.
  cost: 11 tool calls, 9 model calls, 7,075 tokens

[#finops-filings] NEEDS A PERSON: Orchard Health (OCH-2026Q3, OCH-2026Q3.txt)
  operating income is not stated in the filing (it gives adjusted EBITDA only); I have not estimated it
  cost: 4 tool calls, 5 model calls, 2,929 tokens

[#finops-filings] FAILED: Castellan Logistics (CTL-2026Q3, CTL-2026Q3.txt)
  stopped after 14 tool calls without an accepted draft (budget 14)
  cost: 14 tool calls, 14 model calls, 10,868 tokens
```

The draft carries each figure with the line it came from, so the analyst checks five numbers against five quotes and does not re-read the filing. Orchard Health published a trading update with no operating income; the agent stopped after four calls and said so. Castellan reports only by segment, and the scripted model's third flaw is to page through the three segment tables again and again looking for a consolidated total. The budget stopped it at 14 calls. Without the budget that job would still be running.

Of the seven jobs, five produced drafts and two went to a person with a reason. For a first version that is a good result: the two filings the agent could not handle are the two unusual ones, and the analysts were told within the same minute.

### Where the output goes

A background agent's result has to land somewhere. The usual destinations are a ticket (created or commented on), a pull request, a chat message, a row in a database, or a draft waiting in a review queue. Choose with three questions.

- **Where does the team already work?** A result in a tool nobody opens is a result nobody sees. Kvartal's analysts live in a chat channel and a publishing tool, so the message goes to the channel and the draft into the publishing tool's review queue.
- **Is it reversible?** A draft, a pull request and a ticket comment can all be ignored or closed. A published summary or a sent email cannot. Start with the reversible form.
- **Can a person act on it in one step?** The message should contain the result, the evidence and the action (approve, edit, reject), as the approval requests in chapter 12 did.

A pull request is the same pattern for code: a coding agent triggered by an issue does its work on a branch, and the pull request is its draft for review.

### Three triggers, one queue

Webhooks get lost: your receiver was down during a deploy and the sender's retries ran out. An event-driven system that relies only on webhooks silently misses work. The standard remedy is a scheduled **reconciliation**: once a day, ask the provider what it published and enqueue anything you never received. Deduplication makes this safe, because everything you did receive is dropped at the door.

```text
$ python -m ch13.triggers
1. webhook deliveries (the provider's last three never arrive)
   evt_001 HRB-2026Q3.txt: queued
   evt_002 BWF-2026Q3.txt: queued
   evt_002 BWF-2026Q3.txt: duplicate_event
   evt_003 TSS-2026Q3.txt: queued
   evt_004 OCH-2026Q3.txt: queued
   evt_005 CTL-2026Q3.txt: queued
2. an analyst drops two files into the shared folder
   CTL-2026Q3.txt: duplicate_content
   MRP-2026Q3.txt: queued
3. the 07:00 reconciliation against the provider's list of published filings
   MRP-2026Q3-A.txt: missed earlier, queued now
queue: {'queued': 7}
```

All three triggers call the same `enqueue`. The file an analyst dropped in by hand was recognised as work already queued, and the nightly check found the one amendment that never arrived.

## Internal agents for business teams

An **internal agent** is an agent built for a team inside the company (sales, support, finance, operations) to do part of that team's own work. The Kvartal agent is one. Many AI engineering roles at startups are largely this: the engineering is what you have just seen, and most of the difficulty is in choosing the task and getting the result used.

### Finding the task worth automating

Good candidates share most of these properties:

- **It happens often.** A task done twenty times a day repays the work; one done twice a quarter does not, and you will never gather enough examples to test it.
- **A trigger exists.** Something in a system marks the start: a filing arrives, a deal changes stage, a ticket is created.
- **The inputs are reachable.** Everything the person uses to do the task is in systems the agent can read. If half of it is in someone's head, automate something else first.
- **The output can be checked quickly.** Reviewing must be much faster than doing. Five figures with quotes take a minute to check; a forty-page analysis does not.
- **A wrong draft is cheap.** A person reviews before anything leaves the building.
- **The team wants it gone.** Ask what they dread. People adopt help with work they dislike and resist help with work they are proud of.

Find these by watching the work. Ask an analyst to do the task while you sit beside them, and write down every system they open and every judgement they make. The description of a task in a planning document is rarely what the person does.

### Access to internal systems

The agent needs credentials for the CRM, the ticketing system or the data warehouse. Give it its own service account with only the permissions the task needs, read-only wherever possible, and let every write go through a narrow tool. When the agent acts on behalf of a particular employee, it should act with that employee's permissions and not with a shared super-user. Internal data includes customer data and, in Kvartal's case, material that may be market-sensitive before publication, so log what the agent reads and writes. Chapter 15 covers this in depth.

### Start as a draft for review

The first version of an internal agent should produce a draft that a person approves. This is the human-in-the-loop pattern from chapter 12 used as a product decision. It makes mistakes cheap, so you can ship while the agent is still wrong on one filing in four. It builds the team's trust at the rate the agent earns it. And every review is a labelled example: an approval unchanged, an edit showing exactly what was wrong, or a rejection. Those records are your evaluation data and your list of what to fix next.

Remove the review step later, per category, when the numbers support it: for instance, filings from companies whose drafts have been approved unchanged for a quarter. Keep it for the rest.

### Measuring adoption and time saved

An internal agent that is accurate and unused has delivered nothing. **Adoption** is the extent to which the intended users actually use the agent's output in their work. Measure it alongside accuracy, from the review queue's own log:

- **Opened**: the share of drafts a person looked at.
- **Used**: the share approved, with or without edits. This is the headline number.
- **Approved unchanged**: the share needing no edit, the closest thing to accuracy as the users experience it.
- **Rejected**, with the reason, and the size of edits on the rest.
- **Active users**: how many of the team used it this week.
- **Time from trigger to finished work**, against the baseline before the agent.

`ch13/adoption.py` summarises four weeks of a generated review log. Every figure in it, including the 45-minute baseline, is the book's illustration; it shows the shape of the report, not a result.

```text
$ python -m ch13.adoption
week   drafts  opened   used  unchanged  rejected  analysts  median min
1          28     43%    32%        14%       11%    3 of 6          42
2          29     69%    59%        31%       10%    4 of 6          18
3          27     81%    78%        44%        4%    5 of 6          10
4          26     88%    85%        62%        4%    6 of 6           8

manual baseline: about 45 minutes per filing (the team's estimate)
```

Read week 1 carefully. A third of drafts were used and the median time barely moved, because most analysts ignored the drafts and worked as before. An accuracy figure measured only on the drafts that were reviewed would have looked fine and hidden this. The questions week 1 raises are about people: why were 57% of drafts never opened? In this illustration the answers were that the message arrived in a channel half the team had muted, and that two early drafts with unit errors had been passed around as proof the tool could not be trusted.

Be careful with time saved. Get the baseline by timing the task before you ship, or you will have only an estimate, as here. Count the review time, and count the time spent on drafts that were rejected and redone by hand. Report the median and say how it was measured.

### The forward-deployed way of working

The way of working that suits internal agents is often called forward-deployed: the engineer works alongside the team that will use the agent, not from a specification handed over a wall. In practice:

- **Sit with the users.** Watch the task done by hand before writing code, and watch people use the first version. Most of what you learn is not in any ticket.
- **Ship small.** One task, one team, one trigger. Kvartal's first version handled quarterly filings for covered companies and nothing else.
- **Iterate weekly.** Read every rejection and every large edit from the week, fix the most common cause, and tell the team what changed. The jump between weeks 2 and 3 in the table above is that kind of fix.
- **Keep the failure channel short.** The analyst who sees a wrong draft should be able to say so in one click, and you should read it the same day.
- **Hand over something operable.** A queue with visible states, an outbox, budgets and a dead-letter list, so that the team is not dependent on you to know whether it is working.

## Tool walkthrough: a FastAPI webhook receiver, a job queue and a Slack message

The plain-Python version read events from a file. In production they arrive over HTTP. FastAPI is a Python web framework that suits a webhook receiver well: request validation with Pydantic, and a test client that calls the app in-process.

I checked FastAPI's documentation on 1 and 11 December 2026: background tasks (https://fastapi.tiangolo.com/tutorial/background-tasks/), testing (https://fastapi.tiangolo.com/tutorial/testing/), header parameters (https://fastapi.tiangolo.com/tutorial/header-params/), handling errors (https://fastapi.tiangolo.com/tutorial/handling-errors/), response status code (https://fastapi.tiangolo.com/tutorial/response-status-code/) and using the request directly (https://fastapi.tiangolo.com/advanced/using-request-directly/), plus Starlette's request page for reading the raw body (https://starlette.dev/requests/). The receiver was run for this book with `fastapi` 0.165.0 and `httpx` 0.29.0 (`ch13/requirements.txt`) through the test client; no server was started.

The receiver, from `ch13/webhook_app.py`:

```python
app = FastAPI()

@app.post("/webhooks/filings", status_code=202)
async def receive_filing(request: Request, x_kvartal_signature: Annotated[str | None, Header()] = None):
    body = await request.body()
    secret = os.environ["KVARTAL_WEBHOOK_SECRET"]
    if not x_kvartal_signature or not hmac.compare_digest(x_kvartal_signature, sign(body, secret)):
        raise HTTPException(status_code=401, detail="bad signature")
    try:
        event = FilingEvent.model_validate_json(body)
    except ValidationError as exc:
        raise HTTPException(status_code=422, detail=exc.errors(include_url=False, include_input=False))
    if not (DATA / "filings" / event.file).is_file() or "/" in event.file:
        raise HTTPException(status_code=422, detail=f"unknown filing file {event.file!r}")
    status, job_id = JobQueue().enqueue(event.model_dump())
    return {"status": status, "job_id": job_id}
```

It does four things and nothing else.

1. **Verify the sender.** A webhook URL is reachable by anyone who learns it, and this one starts an agent with access to internal data. The usual scheme is a shared secret: the sender computes an HMAC-SHA256 of the raw body and puts it in a header; the receiver computes it again and compares with `hmac.compare_digest`. The signature must be checked over the raw bytes, which is why the handler takes the `Request` and reads the body itself. The header name and scheme here are Kvartal's invention; each real provider documents its own.
2. **Validate the payload** with a Pydantic model, and check that the file name refers to a known filing and not to a path elsewhere on disk.
3. **Enqueue**, which deduplicates.
4. **Answer `202 Accepted`** at once. A duplicate also gets a success response, because the sender's question is "did you receive it?" and the answer is yes. An error status would only cause more retries.

The agent does not run in the request. FastAPI has a `BackgroundTasks` feature that runs a function after the response is sent, and its documentation says that heavier work which does not need to share the app's memory may be better served by a bigger tool such as Celery with a queue. An agent run belongs in that second group: if the web process restarts during a background task, the job is lost, and there is no retry and no concurrency limit. So the receiver writes to the durable queue and a separate worker process (`python -m ch13.worker`) drains it.

Driving the receiver with the test client:

```text
$ python -m ch13.webhook_demo
POST /webhooks/filings
  new event          -> 202 {'status': 'queued', 'job_id': 1}
  same event again   -> 202 {'status': 'duplicate_event', 'job_id': None}
  wrong signature    -> 401 {'detail': 'bad signature'}
  missing field      -> 422 {'detail': [{'type': 'missing', 'loc': ['filing_id'], 'msg': 'Field required'}, {'type': 'missing', 'loc': ['company'], 'msg': 'Field required'}, {'type': 'missing', 'loc': ['file'], 'msg': 'Field required'}]}
  second new event   -> 202 {'status': 'queued', 'job_id': 2}
GET /jobs/1 before the worker runs -> {'job_id': 1, 'status': 'queued', 'attempts': 0, 'outcome': ''}
GET /jobs/1 after  -> {'job_id': 1, 'status': 'done', 'attempts': 1, 'outcome': 'draft'}
GET /jobs/2 after  -> {'job_id': 2, 'status': 'done', 'attempts': 1, 'outcome': 'needs_human'}

delivered 2 message(s); a second pass delivers 0
the text that would be posted to Slack for job 2:

[#finops-filings] NEEDS A PERSON: Orchard Health (OCH-2026Q3, OCH-2026Q3.txt)
  operating income is not stated in the filing (it gives adjusted EBITDA only); I have not estimated it
  cost: 4 tool calls, 5 model calls, 2,929 tokens
```

The same tests are in `ch13/test_webhook.py` (`python -m pytest ch13 -q` runs 11 tests with FastAPI installed and skips that file without it).

### Posting the result to Slack

The last step is delivery. Slack's incoming webhooks are the simplest route: you add an incoming webhook to a Slack app, choose a channel, and Slack gives you a URL; an HTTP POST of JSON with a `text` field to that URL posts a message. I checked Slack's documentation on 1 December 2026 (https://docs.slack.dev/messaging/sending-messages-using-incoming-webhooks/). **This code was written from that documentation and was not executed for this book**, because there is no workspace to post to; the demo above passed a stand-in function that collects the text.

```python
def post_to_slack(text: str) -> None:
    """POST {"text": ...} as JSON to the webhook URL. Slack answers HTTP 200 with the body `ok`."""
    request = urllib.request.Request(
        os.environ["SLACK_WEBHOOK_URL"],
        data=json.dumps({"text": text}).encode(),
        headers={"Content-type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=10) as response:  # raises HTTPError on 4xx/5xx
        if response.read().decode() != "ok":
            raise RuntimeError("Slack did not accept the message")
```

Slack's documentation states that the URL contains a secret, so it comes from the environment and never from the repository. It also lists error responses such as `invalid_payload` and `channel_is_archived` that should not be retried without a fix. `deliver_outbox` in `ch13/notify.py` sends each outbox message once and marks it sent, which is the "second pass delivers 0" line above.

An incoming webhook can only post. If the analysts should approve or reject with a button in the message, or talk to the agent in a thread, you need an app that also receives events from Slack; Slack Bolt for Python is Slack's framework for that. A Microsoft Teams webhook or an email would fill the same role.

Mapped to the plain-Python version: FastAPI replaces the loop that read `events.jsonl`, and adds signature checking, payload validation and a status endpoint. The queue, the worker, the agent, the completion checks and the outbox are unchanged. For the queue itself, Celery or RQ with Redis, or a managed queue such as Amazon SQS, are common choices, and Temporal (chapter 10) covers the queue and the retries together.

## Common mistakes

- **Running the agent inside the webhook request.** The sender times out and retries, and you now have two runs. Store the event, answer, and run it from a queue.
- **No deduplication, or only by event ID.** Redeliveries and differently named events for the same work both produce duplicates. Key the job on what it would process.
- **Trusting only webhooks.** Some are lost. Add a scheduled reconciliation.
- **Letting the model declare success.** Completion criteria must be checked by code against something external: a quote in the source, a prior figure, a schema.
- **No budget.** A looping run at 03:00 is found on the invoice.
- **Failing silently.** Every job must end in a visible message: a draft, a reasoned hand-off or a failure. Retries must end in a dead-letter state someone looks at.
- **Retrying the agent's own failures.** A run that exhausted its budget will do so again. Retry infrastructure errors; send agent failures to a person.
- **Posting where nobody looks**, or posting a result with no evidence, so that reviewing takes as long as doing.
- **Publishing without review in the first version.** Start as a draft; earn the removal of the review step with data.
- **Measuring only accuracy.** Track whether drafts are opened and used, and by how many people.
- **Building from a description of the task.** Watch it done first.

## Summary

A background agent is started by an event and reports to a system, not to a person in a chat. Its shape is trigger, queue, worker, result. Webhooks, queue messages, schedules and file landings all become jobs on one durable queue, where events are deduplicated by ID and by content and a concurrency limit controls how many agents run at once.

With no user to ask, three things stand in for one. Completion criteria are checked by code, here inside the tools that record figures and accept the draft. A budget ends runaway runs. And every job ends with one message: a draft with its evidence, a problem the agent reported, or a failure. Worker crashes are retried a few times and then dead-lettered.

Internal agents for business teams are this engineering applied to a task chosen with care: frequent, triggered, with reachable inputs, quick to check and cheap when wrong. Ship them as draft-for-review tools, give them narrow access, and measure adoption and time to finished work as well as accuracy. Work next to the users, ship one small thing and improve it weekly from their edits and rejections.

A FastAPI receiver adds signature checking and validation at the door and answers `202` immediately; the queue and worker behind it do not change, and a Slack incoming webhook delivers the result to the channel the team already reads.

## Terms introduced

- **background agent**: an agent started by an event instead of a person's message, which runs unattended and delivers its result to another system.
- **trigger**: whatever starts a run, such as a webhook, a queue message, a schedule or a file landing.
- **webhook**: an HTTP request that another system sends to your URL to tell you that something happened there.
- **event-driven**: a design in which work starts in response to recorded events and not to direct requests from a user.
- **job queue**: a durable list of work waiting to be done, from which workers take jobs one at a time.
- **worker**: a process that claims a job from a queue, performs it, records the outcome and repeats.
- **deduplication**: recognising that an event or a piece of work has already been accepted, by event ID or by a key derived from its content, and not doing it again.
- **concurrency limit**: a cap on the number of jobs in flight at once, globally or per key such as a company or a customer.
- **dead-letter state**: where a job is put after its retries are used up, so that it stops being retried and a person looks at it.
- **reconciliation**: a scheduled comparison of what a provider published with what you received, which queues anything that was missed.
- **internal agent**: an agent built for a team inside the company to do part of that team's own work.
- **adoption**: the extent to which the intended users actually use an agent's output, measured by drafts opened, used and approved and by active users.

## Interview questions

**1. Design an agent that reacts to an external event, such as a new document arriving. What are the components?**

A trigger (usually a webhook receiver) that verifies the sender, validates the payload, deduplicates and writes a job to a durable queue, then answers at once. Workers that claim jobs under a concurrency limit and run the agent with a budget. Completion checks in code. A result posted where the team works, with evidence, and a failure path that always reports. A scheduled reconciliation to catch missed events, and retries with a dead-letter state for worker crashes.

**2. Why not run the agent directly in the webhook handler?**

Agent runs take far longer than a webhook sender will wait, so the sender times out and retries, which causes duplicate runs. A run held in the web process is lost if that process restarts, with no retry. And there is no control over how many run at once during a burst. A queue solves all three: fast acknowledgement, durability and a concurrency limit.

**3. The provider sends the same event twice, and sometimes two different events for the same change. How do you avoid double work?**

Deduplicate at enqueue on two keys inside one transaction: the event ID, which catches redelivery, and a business key such as the document ID plus a content hash, which catches differently named events about the same content. Enforce the second with a unique constraint so concurrent receivers cannot both insert. Then make the delivery step idempotent too, since a worker can crash after posting and before marking the job done.

**4. A background agent has no user to ask. How does it know it is done, and what if it cannot finish?**

Done is defined by completion criteria that code checks: required fields present, each backed by a verbatim quote from the source, values consistent with each other and with known history. The model's claim of success is not accepted. If it cannot finish, it has an explicit tool to report the problem and stop, and the instructions say to use it instead of guessing. A step or token budget ends runs that neither finish nor give up, and each of these outcomes produces a message to a person.

**5. Which failures should be retried?**

Infrastructure failures: timeouts, rate limits, a crashed worker. Retry with a limit and backoff, then dead-letter. Do not retry the agent's own outcome, such as running out of budget or reporting that data is missing; the same input will give the same result, so route it to a person with the reason and whatever was found.

**6. You are asked to build an agent for the finance operations team. How do you choose what to automate first?**

Watch the team work and look for a task that is frequent, starts from an event in a system, uses inputs the agent can reach, produces output a person can check much faster than they can produce it, and is cheap if a draft is wrong. Prefer the task the team most wants rid of. Start with one task for one team, as a draft for review.

**7. The agent's drafts are 90% correct but the team is not using them. What do you look at?**

Adoption data from the review log: how many drafts are opened, used, edited and rejected, and by how many people. Then talk to the users. Common causes are delivery in a place nobody looks, review that takes as long as doing the task because the draft has no evidence, an early visible error that cost trust, or a mismatch between what was built and how the task is really done. Accuracy on reviewed drafts alone hides all of these.

**8. When would you remove the human review step from an internal agent?**

Per category, when the log shows a sustained high rate of approval without edits for that category, the cost of an error there is low or reversible, and there is still sampling after the fact to detect drift. Keep review for categories with frequent edits, high stakes or little history.

## Exercises

Solutions are in `code/ch13/solutions/`.

1. **Retries and the dead-letter state.** Write a handler that times out once for one filing and always fails for another. Run the worker and confirm that the first job succeeds on its second attempt, the second is marked `dead` after three, and a failure message is posted for it. Solution: `ex1_retries.py`.
2. **No invented numbers.** Add a completion check that rejects a draft containing any number that is not a recorded figure, a value computed by the tools, or a number that appears in the filing. Test it on the agent's draft and on a draft with a made-up margin forecast appended. Solution: `ex2_no_invented_numbers.py`.
3. **Say what changed.** When an amended filing arrives, the analyst has already reviewed the first draft. Write a function that compares the two results and produces a short revision note listing only the figures that changed. Solution: `ex3_revision_diff.py`.
4. **Replay protection.** A signature alone lets anyone who captures one valid request send it again later. Extend the receiver so that the sender signs a timestamp together with the body, and reject timestamps more than five minutes old. Show a fresh request accepted, a replay rejected, and an old signature with a new timestamp rejected. Solution: `ex4_replay_protection.py` (needs `ch13/requirements.txt`).
