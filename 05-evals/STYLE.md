# Evals book: writing guide for chapter authors

Book 5 of the AI Engineering series. Title: **Evals: Measuring Whether AI Systems Work**.

## Reader

A working software engineer (backend, full-stack or data) who is new to AI. They know Python, tests, APIs, databases and Git. They do not know what a token, a prompt, an embedding, RAG, an agent or a judge is. They are preparing for AI Engineer roles at startups that build LLM products, where shipped production work matters more than theory.

Every AI term is defined in plain words the first time a chapter uses it. If a term was introduced in an earlier chapter (see the ledger below), give a one-clause reminder, not a full re-explanation. Never assume the reader has read another book in the series: when a chapter needs a concept from elsewhere (for example what RAG is), explain it in a short self-contained section first.

## Voice

- Plain, direct, concrete. Say the thing, then show it.
- Start from the simplest version that works, then add depth. Each chapter goes from zero to the level a senior engineer would discuss in a design review.
- Only content an AI Engineer needs in 2026. No history lessons, no filler, no motivational padding, no "in today's fast-moving world".
- Prefer a specific example over a general statement. Use real numbers in examples.
- No hype words, no rhetorical questions as headings, no sentences that set up a reveal. Be honest about what is hard and what is unsettled.
- Second person ("you"). British or American spelling is fine; be consistent within a chapter.
- Do not invent statistics, studies, quotes or product features. If you state a fact about a tool or the industry, it must be something you verified or something clearly marked as the book's own example.

## Chapter structure

Each chapter is one Markdown file, `chapters/NN-slug.md`, 4,000–5,000 words of prose (code not counted), in this order:

1. `# Chapter N: Title`
2. **What you will learn** — 3 to 6 bullets.
3. **Body sections** (`##`), building from zero to depth. Explain the idea, then the mechanics, then the trade-offs and failure modes.
4. **Case scenario** — a `## Case:` section using one of the running companies (below). A realistic situation with a problem, the approach, the numbers and the outcome. It may be woven through the chapter instead of sitting in one section, as long as it is clearly labelled.
5. **Code** — runnable Python, built step by step in the text. Show the important parts inline with the output they print; keep full files in `code/chNN/`.
6. **`## Tool walkthrough: <tool>`** — the same task done with the assigned industry tool, presented as one swappable option. See the tool rules below.
7. **`## Common mistakes`** — the errors practitioners actually make.
8. **`## Summary`** — a short recap.
9. **`## Terms introduced`** — a list in exactly this format, one per line, for every term this chapter is the first to define:
   `- **term**: one-sentence definition.`
10. **`## Interview questions`** — 6 to 8 questions of the kind an AI startup asks, each followed by a model answer of a few sentences.
11. **`## Exercises`** — 3 to 5 hands-on exercises. Put solutions in `code/chNN/solutions/` and say so.

## Running companies (fictional)

Use these and keep their details consistent. Do not use real company names for case scenarios.

- **Helpline** — a customer-support assistant for an online electronics shop. Answers questions about orders, refunds, shipping and warranties; in agent form it can look up orders and issue refunds through tools.
- **Lexa** — a legal assistant that answers questions over contracts and case files, with citations to the source passages. Reviewed by practising lawyers.
- **Journa** — a clinical note-taker that turns a doctor–patient conversation transcript into a structured medical record (symptoms, medications, plan).
- **Kvartal** — search and question answering over company earnings calls and financial filings.
- **Buildr** — an agent that builds and edits web apps from chat instructions, running the code it writes.

## Code rules

- Python 3.11, standard library plus `pytest`. Add another dependency only when the chapter's topic requires it (for example `numpy`/`scipy` in the statistics chapter), and list it in a `code/chNN/requirements.txt`.
- Shared code already exists. **Read it before writing; do not modify it.**
  - `code/common/llm.py` — `ScriptedModel`, `LiveModel`, `get_model`, `Reply`. All model calls go through `model.complete(prompt, system=...)`.
  - `code/evalkit/core.py` — `Case`, `Score`, `run_eval`, `RunResult`, `print_report`, `compare`, `load_cases`, `save_cases`.
  - `code/smoke_test.py` shows them working together.
- Your chapter's code lives in `code/chNN/` (plus `code/chNN/solutions/`). Scripts are run from the `code/` folder as `python -m chNN.script_name`, so imports are `from common import ...` and `from evalkit import ...`. Add an empty `__init__.py` to your folders.
- **Everything must run offline** using `ScriptedModel`, with deterministic output. Build the system under test so that it has realistic, deliberate flaws for the evals to find. Wrap models with `get_model(...)` so the same code runs against a real model when `EVALBOOK_LIVE=1`.
- **Run every script you write** and paste the real output into the chapter. Never show output you did not get. If something cannot be run here, say so in the text.
- Keep code short and readable: type hints, small functions, comments only where the reason is not obvious.
- Sample data goes in `code/chNN/data/`. Make it realistic and varied, not three toy rows, but small enough to read.

## Tool walkthrough rules

The tools are hosted products or libraries whose APIs change. You cannot run most of them here (no accounts or keys).

- Before writing tool code, check the tool's current official documentation on the web. Write only API calls you saw in the documentation, and give the documentation URL and the date you checked (November 2026).
- State plainly in the chapter that the walkthrough code was written from the documentation and was not executed for this book, unless you did execute it.
- If you cannot reach the documentation, describe the workflow in words and screens-level steps and do not write API code from memory.
- Always tie the tool back to the plain-Python version: which part of your own harness the tool replaces, and what it adds.
- Present the tool as one option. Name one or two alternatives in a sentence.

## Term ledger

Which chapter introduces which term. Use these definitions' meaning; word them naturally.

- **Ch 1**: LLM, prompt, output/completion, non-determinism, eval, vibe check, regression, system under test.
- **Ch 2**: test case, dataset (eval set), input, expected output/reference answer, scorer (grader), score, metric, pass rate, baseline, run/experiment, offline vs online eval, token, system prompt, trace.
- **Ch 3**: task function, harness, exact match, contains check, tag/slice, run comparison.
- **Ch 4**: golden set, edge case, synthetic data, coverage, data leakage, train/validation/test split (as used for evals), held-out set, dataset versioning, PII.
- **Ch 5**: code-based scorer, structured output, schema validation, JSON, regex check, precision, recall, F1, tolerance, normalisation.
- **Ch 6**: LLM-as-judge, judge prompt, rubric, binary vs graded scale, calibration, judge agreement, position bias, pairwise comparison, reference-based vs reference-free judging, true/false positive rates of a judge.
- **Ch 7**: human review, annotation, annotator, inter-annotator agreement, Cohen's kappa, review queue, domain expert, labelling guideline, adjudication.
- **Ch 8**: error analysis, failure mode, open coding, axial coding (grouping), failure taxonomy, trace review, root cause.
- **Ch 9**: RAG, retrieval, embedding, chunk, context, top-k, recall@k, precision@k, MRR, nDCG, groundedness/faithfulness, hallucination, answer relevance, citation accuracy.
- **Ch 10**: agent, tool, tool call, trajectory, step, task completion, end state, sandbox, simulated user, cost per task.
- **Ch 11**: classification, confusion matrix, extraction, field-level accuracy, summarisation, coverage vs conciseness, multi-turn conversation eval, ROUGE/BLEU (and their limits), refusal.
- **Ch 12**: regression suite, CI, release gate, threshold, flaky eval, smoke eval vs full eval, snapshot/caching of model outputs.
- **Ch 13**: online evaluation, A/B test, control and treatment, guardrail metric, proxy metric, implicit and explicit feedback, sampling production traffic, drift, shadow traffic.
- **Ch 14**: fine-tuning, base model, frontier model, open-weight model, self-hosted model, overfitting, held-out test set (for training), benchmark, contamination, model upgrade eval.
- **Ch 15**: sample size, variance, standard error, confidence interval, bootstrap, statistical significance, p-value, paired comparison, power, multiple comparisons.
- **Ch 16**: eval programme, eval plan, release criteria, eval debt.
- **Ch 17**: no new technical terms; interview framing only.

## What to hand back

When you finish, report: the files you wrote, the word count of each chapter, which scripts you ran and whether they passed, the documentation URLs you checked for the tool walkthrough, and anything you could not verify.
