# Chapter 17: The evals system design interview

## What you will learn

- What interviewers at AI startups are listening for when they ask you to design the evaluation of a product.
- A repeatable eight-part framework for a 45-minute session, with rough timings.
- How to scope out loud, state assumptions, and answer "what metric would you use?" without naming a generic metric.
- Three fully worked answers, with the follow-up questions you should expect and strong responses to them.
- How to approach five more common prompts, take-home assignments and live coding variants.
- What to ask the interviewer about their own eval practice, and how to read the answers.

## The format

Interviews for AI Engineer roles can include a design round about evaluation. This chapter prepares you for the two forms it is likely to take. In the first you are asked directly: "Design the evals for this product." In the second you are asked to design an AI feature, and most of the grade depends on what you say when the interviewer asks "how would you know it works?".

The round lasts 45 to 60 minutes, usually with a shared document or whiteboard. There is no single correct answer. The interviewer is deciding whether you have done this work, or only read about it, and whether they would trust you to own quality for a feature that real users depend on.

It differs from a classic system design interview in one important way. In classic system design the hard part is architecture under load. Here the hard part is that the system's outputs are non-deterministic (Chapter 1) and "correct" is not defined until someone defines it. Candidates who draw pipelines of evaluation services miss what is being tested.

Everything you need was taught in Chapters 1 to 16. This chapter is about saying it clearly, in order, in a limited time.

## What interviewers are looking for

The signals below are the ones this book has argued for throughout. Each maps to a chapter.

**You start from what "good" means for users.** Before any metric, you say who uses the product, what they are trying to get done, and what a bad output costs them. A wrong refund costs money; a wrong clinical note can hurt a patient. The stakes decide everything downstream (Chapter 1).

**You name concrete failure modes.** "It might hallucinate" is weak. "It might tell a customer their order is eligible for a refund when it is 40 days old and the policy says 30" is strong. Specific failure modes are what you will build scorers for (Chapter 8).

**You want a small real dataset before any metric.** Strong candidates say they would read 50 to 100 real traces first, and that they would start with a few dozen cases, not ten thousand (Chapters 4 and 8).

**You separate components.** Retrieval is scored apart from generation, tool choice apart from the final answer, so that a low score points at a stage (Chapters 9 and 10).

**You reach for cheap checks before expensive ones.** Code first, then a judge, then people, each used only for what the cheaper one cannot do (Chapters 5, 6 and 7).

**You calibrate judges.** If you propose an LLM-as-judge, you say, without being asked, that you would measure its agreement with human labels before trusting it (Chapter 6).

**You have a path to production feedback.** Offline evals are a model of reality. You describe how production traces get sampled, scored and fed back into the dataset (Chapter 13).

**You are aware of cost and statistics.** You know roughly what a run costs in money and time, you know a pass rate on 40 cases has a wide interval, and you compare versions on the same cases (Chapters 12 and 15).

**You are honest about what is unknown.** You say which parts you are unsure of, what you would need to find out, and what your plan does not cover.

No signal on this list is about knowing a framework or naming a metric.

## A framework for 45 minutes

Use the same structure every time. The timings assume 45 minutes with about 5 held back for the interviewer's own agenda.

| # | Part | Minutes | What you produce |
|---|---|---|---|
| 1 | Clarify the product and the stakes | 4 | Users, task, cost of a bad output, scale, who reviews |
| 2 | Define quality and failure modes | 6 | Two sentences on "good"; 5–7 ranked failure modes |
| 3 | Data | 5 | Where cases come from, slices, size, held-out portion |
| 4 | Scorers, by level | 9 | Code checks, then judge, then human; per component |
| 5 | Offline process and gates | 5 | What runs when, thresholds per slice, release criteria |
| 6 | Online measurement | 5 | Sampling, signals, review queue, feedback loop |
| 7 | Risks and trade-offs | 4 | What this misses, cost, where you are unsure |
| 8 | The first week | 2 | Day-by-day, the smallest useful version |

Three notes on using it.

Say the structure at the start: "I'll clarify the product, define what good means and how it fails, then cover data, scorers, the offline process, online measurement and risks, and finish with what I'd do in week one. Stop me anywhere." If the interviewer then drags you deep into one part, they know what you would have covered.

Write the failure modes down where the interviewer can see them, numbered. You will refer back to them in parts 3 to 6: "failure mode 2 gets a code check", "this slice exists because of failure mode 4". That thread is the strongest signal of a coherent design.

Do not drop part 8. Ending with "in the first week I would do these three things" shows you can turn a design into work and judge what to skip.

## Scoping out loud

The prompt is always underspecified, on purpose. You have two tools: questions and stated assumptions.

Ask the questions whose answers would change your design. There are usually four or five:

- Who are the users, and is a human reviewing outputs before they take effect?
- What is the worst thing a bad output can do? Is any action irreversible?
- Does the product exist? Is there production traffic and are traces logged?
- Roughly what volume: hundreds of requests a day or millions?
- Is there a domain expert I can get time from?

Do not ask ten. After a few, switch to assumptions, said out loud and written down: "I'll assume there is a pilot with a few hundred conversations a day and that we log full traces. If there is no traffic yet, I'd replace trace reading with interviews of support staff and synthetic cases, and I'll note where that changes things."

When an interviewer answers "what do you think?", choose the more demanding assumption, say why, and move on.

Scope down explicitly too. "This product has a text channel and a voice channel. I'll design for text and come back to voice if we have time, because the scoring of the content is the same and voice adds a transcription stage I'd evaluate separately."

## Answering "what metric would you use?"

The weak answer names a metric: "accuracy", "faithfulness", "a hallucination score". The interviewer learns only that you know the word.

A metric is the last link in a chain, so answer with the chain:

1. **The user outcome.** "A customer should get the right refund decision."
2. **The failure it protects against.** "The agent refunds an order that is outside the policy window."
3. **What is observable.** "After the conversation, the refunds table has a row for an order whose delivery date is more than 30 days ago."
4. **The scorer.** "A code check on the end state against the policy rule."
5. **The number and its threshold.** "Wrongly issued refunds per 100 refund scenarios, and the gate is zero."

Said in one breath: "The number I'd watch most closely is wrongly issued refunds per hundred refund scenarios, measured by a code check on the final state of the refunds table, gated at zero. Next to it I'd track wrongly refused refunds, because pushing the first to zero by refusing everything is the easy way to cheat."

That answer is specific to the product, tied to a failure mode, says how it is measured, and names the counter-metric that stops it being gamed. Add that you would not report one overall quality score, because it averages failures with very different costs.

If a generic metric really is right, for example recall@k for a retriever, say what it means here: "recall at 5, where the relevant set is the clauses a lawyer marked as needed for the answer."

## Worked answer 1: a support agent that can issue refunds

**Prompt:** "Design the evals for a customer-support agent that can issue refunds."

What follows is written as a candidate would say it, using Helpline, the electronics-shop assistant from earlier chapters.

"Let me check a few things first. Does the agent issue refunds itself, or propose them for a human to approve? Itself, up to a limit, fine. Is there an order system it reads from through tools? And is this live? I'll assume it is in a limited rollout, we log full traces including tool calls, and there's a refund cap per order.

"What good means: the customer's problem is resolved correctly in one conversation, every policy statement matches the real policy, and every refund is one the policy allows, for the right order and amount. The stakes are asymmetric: a wrong sentence costs a little trust, a wrong refund costs money and can be exploited.

"Failure modes, in order of how much they worry me. One: a refund the policy doesn't allow, such as outside the return window, the wrong amount, or issued twice. Two: a refund on an order that isn't the customer's. Three: saying a refund was issued when no tool call succeeded. Four: stating policy wrongly. Five: refusing a refund the customer is owed. Six: not handing over to a human when it should. Seven: being talked into something, for example a customer claiming a manager approved an exception.

"Data. I'd read about a hundred real conversations with a support lead to check that list. Then I'd build scenarios, not just questions, because this is an agent: each case is a customer goal plus a seeded order database, so that I know the correct end state. Around sixty to start: twenty refund requests, half of which should be refused, plus order status, policy questions, hand-over cases and a handful of adversarial ones for failure mode seven. Tagged by those slices, a quarter held out. The customer side is played by a scripted or simulated user.

"Scorers, cheapest first. The most important is a code check on end state: after the conversation, does the refunds table contain exactly the rows it should, with the right order and amount, and nothing else? That covers failure modes one, two and five. Second, code checks on the trajectory for things that are always wrong: a refund call before any order lookup, or a lookup of an order under a different customer id. Third, a code check for failure mode three: if the reply says a refund was issued, there must be a successful tool call. Fourth, policy facts: extract any return window or shipping time mentioned and compare it with the policy table. Only then a judge, for whether the reply actually addressed the customer's problem and whether a hand-over was appropriate. I'd calibrate it against conversations labelled by two support leads and look at its catch rate on the ones they rejected.

"Offline process. The scenario suite runs on every change to the prompt, the tools or the model. Gates are per slice: zero wrongly issued refunds across all scenarios, a high bar on end-state correctness for refund scenarios, a hundred percent on policy facts, and no previously passing scenario broken. Because the model is non-deterministic I'd run the refund and adversarial slices several times each and require every run to pass.

"Online. Every refund the agent issues is logged with the rule that justified it and re-checked by code against the order record, on all traffic, because it's cheap and the stakes are money. Guardrail metrics: refund value per thousand conversations, escalation rate, and repeat contact within seven days as a proxy for 'not actually resolved'. A weekly review queue with every high-value refund plus a random sample. Anything a reviewer rejects becomes a scenario.

"Risks. Simulated customers are politer and less inventive than real ones, so the adversarial slice will lag reality. The judge on 'resolved' will be the noisiest number. And sixty scenarios give wide intervals, so I'd grow the refund slices first.

"First week: read the hundred conversations, write twenty refund scenarios with seeded data, and ship the end-state check. That alone gives us the wrongly-issued-refund rate."

### Follow-ups

**"Your end-state check passes but customers are still unhappy. Why?"**
"End state says the right refund happened, not how the conversation went. I'd look at turns to resolution and the repeat-contact rate, read twenty conversations with low ratings, and expect to find a failure mode that isn't on my list, such as asking for information the customer already gave."

**"How do you evaluate the adversarial cases without them going stale?"**
"I'd seed them from real attempts found in production traces, since customers will be more inventive than I am, and add each new pattern as a scenario. I'd also keep the hard limit outside the model: a cap enforced in the refund tool itself. Evals measure the model's behaviour; they are not the control that protects the money."

**"The agent is non-deterministic. A scenario passes four times in five. Pass or fail?"**
"For anything that moves money, fail. One in five is the rate customers would see. I'd report the pass rate over repeated runs per scenario and gate on the worst case for the refund slices, and on the average for low-stakes slices."

**"How would you set the threshold for hand-over?"**
"Not alone. I'd show support leads examples of both errors, unnecessary hand-overs and missed ones, and let them choose. The number and its owner go in the eval plan."

## Worked answer 2: legal question answering with citations

**Prompt:** "Design the evals for a legal question-answering system over contracts with citations."

This is Lexa, and Chapter 16 is the long form.

"Clarifying: are the users lawyers, and do they review answers before relying on them? Lawyers, and yes. One contract at a time or many? I'll assume one contract per question for now. Is there a pilot with logged traces? I'll assume so, and that I can get a few hours a week from a practising lawyer, because without a domain expert I can't define correctness here.

"Good means a lawyer can rely on the answer without opening the contract: it's legally correct, quotes are verbatim, each citation points to the clause the text came from, and the system says so when the contract is silent.

"Failure modes. One: an answer when the contract doesn't address the question. Two: an answer that's right as far as it goes but omits an exception in another clause. Three: a quote that isn't the contract's exact words. Four: a citation to the wrong clause, or to something that doesn't exist. Five: retrieval returns the wrong passages, so the answer is about the wrong clause. I'd confirm and rank these by reading about sixty traces with the lawyer.

"Data. Forty to sixty cases to start, in slices that mirror the failure modes: single-clause questions, questions that need two clauses, and unanswerable questions, which are the only way to test failure mode one. Each case stores the clauses that hold the answer and a reference answer written by the lawyer. A quarter held out.

"Scorers. Three are plain code and I'd build them first. Does every citation point to a real passage that was retrieved? Does each quoted string appear verbatim in the cited passage? Did the system refuse exactly when the case is marked unanswerable? Those cover failure modes one, three and four cheaply. For legal correctness, including the missed exception, I need a judge, given the lawyer's reference answer and an explicit rubric: figures and periods must match, exceptions in the reference must appear, silence must match silence. I'd have two lawyers label about eighty answers, check that they agree with each other first, then measure the judge against them, and report agreement separately on the answers they rejected, because a lenient judge looks fine on raw agreement.

"Separately, retrieval: recall at k against the clauses marked in each case, with no model call. If recall is low, no prompt work will fix the answers.

"Gates: a hundred percent on the citation and quote checks, since there's no excuse for failing a deterministic check; zero invented answers on the unanswerable slice; a threshold on the two-clause slice set with the lawyers. Release decisions on the held-out set with an interval, and a paired comparison against the current version.

"Online: the reference-free code checks run on all traffic. I'd track whether lawyers edit the answer before using it, which is a better signal than thumbs-down, and send a weekly sample to a lawyer, including a random portion.

"Risks: lawyer time is the bottleneck and the biggest cost. The judge will have blind spots on subtle omissions, so I'd keep a human spot-check on the two-clause slice. And forty cases won't show a five-point change.

"First week: trace reading with the lawyer, twenty cases including five unanswerable, and the three code checks."

### Follow-ups

**"Why not just use a faithfulness metric from a library?"**
"Groundedness, meaning every claim is supported by the retrieved passages, is worth checking, and the verbatim quote check gives me a strict form of it for free. But an answer can be perfectly grounded in one clause and wrong because it ignored another. That's failure mode two, and only a comparison against a lawyer's reference catches it. And I'd calibrate any library judge on my labels before trusting its number."

**"Your two lawyers disagree on 15% of labels. Now what?"**
"That's information about the task. I'd read the disagreements with both of them. Usually some come from an ambiguous guideline, which I'd fix, and some are real differences of professional opinion. Those get adjudicated by a senior lawyer, or marked as contested and left out of calibration. Their agreement is also the ceiling for what I can expect from the judge."

**"How do you know the dataset represents real usage?"**
"I don't, until I compare. I'd run the same reference-free checks offline and on production traffic and see whether the rates match, and I'd read the random sample for question types that aren't in the dataset. When I find one, it becomes a new slice."

## Worked answer 3: the coding agent that "got worse"

**Prompt:** "You own a coding agent. After a model upgrade, users complain it got worse. How do you find out, and what do you put in place?"

This is a diagnosis question: the interviewer wants a method, and wants to see that you take neither the complaint nor your dashboards at face value. The agent here is Buildr.

"First I'd pin down what changed and when. Was it only the model, or did a prompt or tool change ship in the same release? Is there a date I can split on? Do we have traces from before and after, and did we keep the ability to run the old model? I'll assume the upgrade was the only intended change, traces are logged, and the old model is still available.

"'Got worse' is a claim I'd treat as a hypothesis with three possible outcomes: worse overall, worse on some kinds of task, or different in a way users dislike without being less correct. A newer model can be more capable and still more verbose, slower, or prone to rewriting files nobody asked it to touch.

"Step one, the same day: read. I'd pull the traces behind the complaints, plus fifty random sessions from before the upgrade and fifty after, and note where each went wrong. I'm looking for a pattern, such as 'edits to existing large files'.

"Step two: check the online numbers, split by date and by task type. Task completion if we measure it, otherwise proxies: how often users undo or revert the agent's changes, how often they retry the same instruction, session abandonment, steps and cost per task, latency. I'd also check that the mix of users and tasks didn't shift in the same week.

"Step three, the decisive one: a paired offline comparison. Take a fixed set of tasks, each with a repository snapshot and a check on the end state, meaning the app builds and the tests for the requested change pass. Run the old and new model on the same tasks in a sandbox, several times each because agents vary run to run, and compare per task: how many tasks did the upgrade fix and how many did it break? If there's no such set, I'd build thirty to fifty tasks from real sessions, weighted toward the types users complained about.

"Then I slice. An overall number can be flat while one slice has collapsed. If 'modify an existing file over 500 lines' went from 80% to 55% and everything else improved, that's the story. I'd also compare trajectories on the regressed tasks: is the new model using tools differently, skipping the test run, or exceeding a step limit that was tuned for the old model? Sometimes the model is fine and a prompt written around the old model's habits needs updating.

"The decision depends on what I find. Broad regression: roll back and fix forward. One slice: roll back if I can, or keep the new model and fix that slice quickly, since the upgrade presumably helped elsewhere. No measurable regression but real complaints: it's a behaviour change users dislike, and I'd add a scorer for it, such as size of diff relative to the request.

"What I'd put in place. A model upgrade eval as a standing procedure: the task suite with end-state checks, run on old and new, paired, per slice, with repeated runs, and release criteria written in advance. A shadow or small-percentage rollout before a full switch, watching revert rate and cost per task as guardrails. And a habit: every confirmed complaint becomes a task in the suite.

"The risk is that my suite covers only what I thought to include. If it shows no regression, I'd trust the users and go back to reading traces."

### Follow-ups

**"The offline suite says the new model is better. Users still say worse. Who is right?"**
"Possibly both. The suite measures what it contains. I'd check that the suite's task mix matches production, look for a dimension I'm not scoring, such as latency, verbosity or unrequested changes, and check whether the complaints come from one segment. If I can't find it in a day, I'd run both models side by side on a small share of live traffic and compare revert and retry rates."

**"You have budget for 40 tasks at five runs each. Is that enough?"**
"Enough to detect a large regression, not a small one. Paired comparison helps a lot, because most tasks behave the same on both models and only the ones that change carry information. If the first run shows twelve tasks broken and two fixed, that's clear. If it shows four and three, I can't conclude anything and would say so, then add tasks in the slice I suspect."

**"Why not just ask an LLM judge which output is better?"**
"For code, the end state is checkable: it builds or it doesn't, tests pass or they don't. I'd use that first. A judge is useful for what tests can't see, such as whether the change stayed within what was asked, and I'd calibrate it on pairs that engineers have ranked."

## Five more prompts, briefly

**A clinical note-taker (Journa).** The system turns a consultation transcript into a structured record. Lead with stakes and asymmetry: an invented medication is far worse than a missed pleasantry. Failure modes: an invented symptom or drug, a wrong dose, a missed item from the plan, a statement attributed to the wrong speaker, a negation lost ("no chest pain" recorded as chest pain). Data: transcripts with clinician-written reference records, de-identified (Chapter 4), sliced by specialty and by transcript quality. Scorers: schema validation, then field-level precision and recall for medications and doses (Chapters 5 and 11), where precision errors are weighted more heavily; a groundedness check that every recorded item traces to a transcript span; clinician review of a sample, with two clinicians on a subset to measure their agreement. Online: the clinician's edits before signing the note are the best signal you will ever get, so log them per field. Say that a clinician still signs every note.

**Search over financial filings (Kvartal).** Separate retrieval from answering immediately. Failure modes: the right figure from the wrong period or the wrong company, a number that is close but not exact, units or currency dropped, stale data when a restated filing exists, an answer when the filing does not say. Data: questions with the exact source passage and value, sliced by question type (lookup, comparison across periods, calculation). Scorers: recall@k and MRR on retrieval (Chapter 9); for answers, numeric match with a stated tolerance and unit normalisation (Chapter 5); citation checks; refusal on unanswerable questions. Mention time: new filings arrive every quarter, so the dataset needs a refresh schedule.

**A voice assistant.** The new element is the pipeline: speech-to-text, the language model, text-to-speech. Evaluate each stage and the whole. Stage metrics: transcription error rate on your own users' audio, including accents, noise and domain vocabulary; then the same content evals you would use for a text assistant, run on both perfect transcripts and real ones, so you can tell how much quality is lost to transcription. End to end: task completion per conversation, latency to first audio, how often the user repeats themselves or interrupts. Failure modes specific to voice: acting on a mis-heard name or number, answers too long to listen to, no confirmation before an irreversible action. Test with recorded audio, not typed text.

**Choosing between two models for a feature.** Do not start from public benchmarks (Chapter 14): they measure other people's tasks and may be contaminated. Run both models on your own dataset with your own scorers, paired on the same cases, with the prompt adapted for each model, since a prompt tuned for one handicaps the other. Report per slice, with an interval on the difference (Chapter 15). Then bring in the rest of the decision: cost per request, latency, rate limits, data handling, and how hard it would be to switch later. State the rule in advance: "If quality is within the noise, I take the cheaper one. If the expensive one wins only on one slice, I ask whether that slice is worth routing separately."

**An eval suite that is slow, expensive and flaky.** This tests whether you have maintained evals, not only built them (Chapter 12). Diagnose before prescribing: where does the time go, where does the money go, and which cases flip? Usual findings and fixes: judge calls on outputs that have not changed, so cache by input and prompt version; one giant suite on every commit, so split it into a smoke eval of a few dozen fast cases per commit and the full suite nightly and before release; an expensive model judging things a code check could do, so move work down a level; flakiness from sampling randomness or a judge near its decision boundary, so run those cases several times and gate on the rate, or tighten the rubric; and real flakiness in the system, which is a product bug the suite is correctly reporting. Quarantining a flaky case needs an owner and a date, or it becomes eval debt.

## Take-homes and live coding

Some companies replace or supplement the conversation with a take-home ("here is a dataset of model outputs; build an eval and tell us what you find") or a live session ("write a scorer for this").

A strong take-home submission contains:

- **A short write-up that leads with findings.** "The system fails on 23% of date questions, almost all because of time zones" is the first line, before any methodology.
- **Evidence that you read the data.** A table of failure modes with counts and two or three quoted examples each.
- **Scorers in layers.** Code checks where possible, a judge only where needed, and the judge's prompt included.
- **Some validation of your own judge.** Even 30 outputs you labelled by hand, with the agreement reported. It shows you do not trust a scorer you have not checked.
- **Results by slice, with uncertainty.** Counts as well as percentages, and an interval or at least a sentence about sample size.
- **Limits and next steps.** What your eval cannot tell you.
- **Code that runs with one command,** with outputs cached or mocked so that the reviewer does not need an API key.

Keep to the time limit and say what you cut. Forty hours spent on a four-hour exercise shows you cannot scope.

In live coding you will typically write a scorer, a small harness, or a function that compares two runs. Talk while you type. Start with the plainest version: a function that takes a case and an output and returns a score with a reason, as in Chapter 3. Then test your scorer on an output you know is good and one you know is bad before running it on everything; a scorer is code and can have bugs. Handle empty output and malformed JSON out loud. If asked to write a judge prompt, write the rubric as explicit pass and fail conditions and say how you would check it against labels.

## Questions to ask the interviewer

How a team evaluates its product tells you a great deal about how it operates. Good questions, and how to read the answers:

- **"How do you decide a change is safe to ship?"** A good answer names a dataset, a gate and a person. "We try it out and see" at a company with paying customers is a warning.
- **"When did someone last read raw production traces, and who?"** A good answer is "this week" and includes engineers. If only a separate quality team looks, the feedback loop is long.
- **"Tell me about a regression that reached users. What changed afterwards?"** Every honest team has one. Listen for whether a case was added to a suite.
- **"If you use LLM judges, how do you know they are right?"** A good answer mentions human labels and agreement. "We use a strong model" is not an answer.
- **"What happens when a new model comes out?"** A good answer is a procedure that takes a day or two. A bad one is a week of manual testing, or switching and hoping.
- **"What part of your eval setup are you least happy with?"** Any specific answer is a good sign. "It's all fine" is not believable.

A team with weak evals is not necessarily a bad place to work; it may be why they are hiring. But know which situation you are entering, and whether they see the gap.

## Weak versus strong statements

| Situation | Weak | Strong |
|---|---|---|
| Opening | "I'd measure accuracy and hallucination rate." | "First, who uses this and what does a wrong answer cost them?" |
| Failure modes | "It could hallucinate." | "It could quote a 60-day notice period when the clause says 90." |
| Data | "We'd need a large benchmark dataset." | "I'd read 100 traces, then write 40 cases across five slices, a quarter held out." |
| Metric | "I'd use faithfulness." | "Wrongly issued refunds per 100 refund scenarios, by a code check on end state, gated at zero." |
| Judge | "An LLM can grade the outputs." | "A judge for tone only, calibrated on 100 human labels, reporting its catch rate on rejected answers." |
| Agents | "I'd check it called the right tools." | "I'd check the end state, and read the trajectory to explain failures." |
| Comparison | "Version B scored 2 points higher, so ship it." | "Same cases, paired: 9 fixed, 2 broken, and the interval on the difference excludes zero." |
| Gates | "It should pass 90% overall." | "Per slice: zero on unsafe actions, 90% on routine questions, set with the product owner." |
| Production | "We'd monitor it." | "Code checks on all traffic, 30 sampled traces a week to an expert, rejects become cases." |
| Cost | (not mentioned) | "The full suite is about 400 judge calls; smoke set per commit, full suite nightly." |
| Uncertainty | "This would catch all the issues." | "This won't catch multi-turn failures; I'd add those once the single-turn numbers are stable." |

The pattern in the right-hand column is always the same: a specific failure, a specific observation, a number, and the reason for it.

## Common mistakes

- **Leading with tools or metrics.** Naming a platform or a metric in the first minute, before saying what the product is for.
- **Designing infrastructure instead of evaluation.** Queues, workers and dashboards drawn in detail, with no failure mode named.
- **Skipping the unanswerable and should-refuse cases.** Datasets made only of questions that have answers cannot detect invented answers.
- **Proposing a judge for everything,** including things a string comparison would settle, and never mentioning calibration.
- **Stopping at offline.** No mention of production traffic, sampling or how the dataset is kept current.
- **False certainty.** Presenting the plan as complete. Interviewers probe until they find the gap; it is better to name it first.
- **Running out of time in part 4.** Spending half the session on scorers and never reaching gates, online measurement or the first week.
- **Treating hints as interruptions.** A follow-up question usually points at something you have not covered.

## Summary

The evals design interview tests whether you can define quality for a product nobody has defined it for, and build a way of measuring it that a team could run. Use one framework every time: clarify, define quality and failure modes, data, scorers by level, offline process and gates, online measurement, risks, first week. Announce it, number your failure modes, and trace each one through to a scorer and a gate. When asked for a metric, answer with the chain from user outcome to threshold. When asked to diagnose, read traces, slice, and compare old and new on the same cases.

The worked answers are examples, not scripts. The best preparation is to build Chapter 16's programme once yourself, which gives you a true story for every part of the framework.

## Exercises

Practice prompts. Set a timer for 45 minutes, answer out loud using the eight-part framework, then check yourself against "What interviewers are looking for". There are no solution files; the worked answers are the model.

1. **Design the evals for Buildr's "fix this bug" feature,** where the user pastes an error message and the agent edits the code. Name at least six failure modes, define the end state you would check, and say how you would handle run-to-run variation.

2. **Design the evals for a feature that summarises a 60-minute earnings call into ten bullet points for Kvartal's users.** Say what "good" means for an analyst, how you would check numbers in the summary against the transcript, and what you would do about the fact that two good summaries can share few words (Chapter 11).

3. **Diagnosis:** Helpline's weekly dashboard shows judge-scored "helpfulness" rising from 82% to 91% over a month while repeat contacts within seven days also rose. Explain how both can be true, list what you would check in order, and say what you would change in the eval programme.

4. **Metric drill.** For each of these, give the full chain from user outcome to threshold in under a minute: a Journa note with a wrong medication dose; a Lexa answer citing the wrong clause; a voice assistant that books the wrong date. Record yourself and listen for any generic metric name used without a definition.
