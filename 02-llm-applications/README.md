# LLM Applications and Context Engineering: Building Reliable Features on Model APIs

Book 2 of the AI Engineering series, and the third one written.

This book takes a working software engineer who has never called a language model to the point where they can design, build and ship a reliable LLM feature, and explain its design in an interview. It assumes you know Python, tests, APIs and Git. It assumes nothing about AI: every term is defined when it first appears.

## Chapters

| # | Chapter | What it covers |
|---|---|---|
| 1 | [How LLMs work, for builders](chapters/01-how-llms-work.md) | Tokens, context windows, sampling, why outputs vary |
| 2 | [Your first calls](chapters/02-first-calls.md) | Messages, system prompts, parameters, streaming, errors |
| 3 | [Prompt design](chapters/03-prompt-design.md) | Instructions, examples, and iterating against a test set |
| 4 | [Structured outputs and extraction](chapters/04-structured-outputs.md) | Schemas, validation, repair, evidence quotes |
| 5 | [Tool calling basics](chapters/05-tool-calling.md) | Letting the model call your functions |
| 6 | [Context engineering](chapters/06-context-engineering.md) | What goes in the window, in what order, and what to leave out |
| 7 | [Managing long conversations](chapters/07-long-conversations.md) | Trimming, summarising, pinned facts, stored state |
| 8 | [Prompt caching, batching and token budgets](chapters/08-caching-batching-budgets.md) | Cost and latency from day one |
| 9 | [Choosing a model per task](chapters/09-choosing-models.md) | Capability, price, speed, routing and cascades |
| 10 | [Grounding and hallucination control](chapters/10-grounding.md) | Citations, verification, "I don't know" |
| 11 | [Multimodal inputs](chapters/11-multimodal.md) | Documents, images and audio |
| 12 | [When not to use an LLM](chapters/12-when-not-to-use-an-llm.md) | Rules, classifiers and search as alternatives |
| 13 | [Frameworks or your own code](chapters/13-frameworks.md) | LangChain, LlamaIndex and the case for thin wrappers |
| 14 | [Failure modes and defensive design](chapters/14-failure-modes.md) | Timeouts, retries, fallbacks, degraded modes |
| 15 | [Capstone](chapters/15-capstone.md) | An extraction and Q&A feature, end to end |

A combined [glossary](glossary.md) lists every term with the chapter that introduces it.

## What this book leaves to the others

Retrieval and search are Book 3. Agents are Book 4; chapter 5 here stops at a single tool round trip. Evaluation is Book 5; this book uses small test sets and says where the depth is. Running a feature in production is Book 6.

## How each chapter works

Every chapter explains the idea from zero, works through a case at one of five fictional companies, builds runnable Python step by step, shows the same task in one industry tool, and ends with interview questions and exercises.

The five companies recur across the series:

- **Helpline**: a customer-support assistant for an online electronics shop.
- **Lexa**: a legal assistant answering questions over contracts, with citations.
- **Journa**: a clinical note-taker that turns a conversation into a structured record.
- **Kvartal**: search and question answering over earnings calls and filings.
- **Buildr**: an agent that builds and edits web apps.

The legal and medical examples are fictional illustrations. They are not legal or clinical guidance.

## Running the code

You need Python 3.11 or later.

```bash
cd code
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python smoke_test.py
```

Each chapter's code is in `code/chNN/`. Run scripts from the `code/` folder, for example `python -m ch04.<script>`; each chapter names its scripts. Chapters that need another library list it in `code/chNN/requirements.txt`.

### Offline by default

Every example runs without a network connection or an account. Model calls go through a scripted stand-in whose replies are programmed, including the flaws each chapter is about, so the output printed in the book is the output you get. Quality, latency and cost figures produced this way are illustrations, and the chapters say so.

To run the same code against a real model, set `AIBOOK_LIVE=1`. Live mode uses the Anthropic Python SDK and needs credentials (an `ANTHROPIC_API_KEY`). Choose the model with `AIBOOK_MODEL`; the default is `claude-opus-5-5`. Live runs cost money and their output will differ from the book's.

### Tool walkthroughs

The walkthroughs were written from each provider's or library's documentation as of December 2026. Each chapter says whether its walkthrough code was executed for this book. Provider SDK calls were not executed, because they need keys. Model names, prices and limits are quoted with the date they were checked; check the linked documentation before relying on them.

## Layout

```
02-llm-applications/
  README.md
  PLAN.md           chapter plan used by the authors
  glossary.md
  chapters/         one Markdown file per chapter
  code/
    common/         model interface: scripted and live
    chNN/           each chapter's scripts, data and exercise solutions
```

The writing guide for the series is in [`../SERIES-STYLE.md`](../SERIES-STYLE.md).
