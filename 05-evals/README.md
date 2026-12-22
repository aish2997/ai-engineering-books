# Evals: Measuring Whether AI Systems Work

Book 5 of the AI Engineering series, and the first one written.

This book takes a working software engineer who has never built with language models to the point where they can design, build and run the evaluation of a production AI system, and explain that design in an interview. It assumes you know Python, tests, APIs and Git. It assumes nothing about AI: every term is defined when it first appears.

## Chapters

| # | Chapter | What it covers |
|---|---|---|
| 1 | [Why evals](chapters/01-why-evals.md) | What an LLM is, why ordinary tests are not enough, what an eval is |
| 2 | [The vocabulary of evals](chapters/02-vocabulary.md) | Cases, datasets, scorers, metrics, baselines, runs, traces |
| 3 | [Your first eval in plain Python](chapters/03-first-eval.md) | Building a small harness and using it on a support assistant |
| 4 | [Building eval datasets](chapters/04-datasets.md) | Real traffic, edge cases, synthetic data, held-out sets |
| 5 | [Code-based scorers](chapters/05-code-scorers.md) | Schema checks, precision and recall, everything code can grade |
| 6 | [LLM-as-judge](chapters/06-llm-as-judge.md) | Writing a judge, calibrating it against people, its biases |
| 7 | [Human and domain-expert review](chapters/07-human-review.md) | Guidelines, agreement, review queues, cost |
| 8 | [Error analysis](chapters/08-error-analysis.md) | Reading traces, naming failure modes, deciding what to fix |
| 9 | [Evaluating retrieval and RAG](chapters/09-rag-evals.md) | Retrieval metrics, groundedness, citations |
| 10 | [Evaluating agents](chapters/10-agent-evals.md) | Outcomes, trajectories, tools, cost, repeated trials |
| 11 | [Classification, extraction, summarisation, conversation](chapters/11-task-types.md) | What to measure for each common task |
| 12 | [Regression suites and CI](chapters/12-regression-ci.md) | Evals on every change, gates, flakiness |
| 13 | [Online evaluation](chapters/13-online-evaluation.md) | A/B tests, production feedback, drift |
| 14 | [Evaluating models](chapters/14-models.md) | Frontier, fine-tuned and self-hosted models; upgrades |
| 15 | [Statistics for evals](chapters/15-statistics.md) | Intervals, paired comparisons, sample size |
| 16 | [Capstone](chapters/16-capstone.md) | One product's eval programme, start to release gate |
| 17 | [The evals system design interview](chapters/17-system-design-interview.md) | A framework and worked answers |

A combined [glossary](glossary.md) lists every term with the chapter that introduces it.

## How each chapter works

Every chapter explains the idea from zero, works through a case at one of five fictional companies, builds runnable Python step by step, shows the same task in one industry tool, and ends with interview questions and exercises.

The five companies recur so that you see the same systems from several angles:

- **Helpline**: a customer-support assistant for an online electronics shop.
- **Lexa**: a legal assistant answering questions over contracts, with citations.
- **Journa**: a clinical note-taker that turns a conversation into a structured record.
- **Kvartal**: search and question answering over earnings calls and filings.
- **Buildr**: an agent that builds and edits web apps.

## Running the code

You need Python 3.11 or later.

```bash
cd code
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python smoke_test.py
```

Each chapter's code is in `code/chNN/`. Run scripts from the `code/` folder:

```bash
python -m ch03.run_baseline
```

### Offline by default

Every example runs without a network connection or an account. Model calls go through a scripted stand-in that returns fixed replies, so the output printed in the book is the output you get.

To run the same code against a real model, set `EVALBOOK_LIVE=1`. Live mode uses the Anthropic Python SDK and needs credentials (an `ANTHROPIC_API_KEY`, or a profile from `ant auth login`). Choose the model with `EVALBOOK_MODEL`; the default is `claude-opus-5-5`. Live runs cost money and their output will differ from the book's.

### Tool walkthroughs

The walkthroughs for hosted tools (Braintrust, Langfuse, LangSmith, MLflow and others) were written from each tool's documentation as of November 2026. Unless a chapter says otherwise, that code was not executed for this book, because it needs accounts and keys. Check the linked documentation before relying on it; these APIs change.

## Layout

```
05-evals/
  README.md
  STYLE.md          writing guide used for every chapter
  glossary.md
  chapters/         one Markdown file per chapter
  code/
    common/         model interface: scripted and live
    evalkit/        the small eval harness built in chapter 3
    chNN/           each chapter's scripts, data and exercise solutions
```
