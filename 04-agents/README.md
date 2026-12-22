# Agents: Building Systems Where the Model Takes the Steps

Book 4 of the AI Engineering series, and the second one written.

This book takes a working software engineer who has never built with language models to the point where they can design, build and run a production agent, and defend that design in an interview. It assumes you know Python, tests, APIs and Git. It assumes nothing about AI: every term is defined when it first appears, and you do not need to have read any other book in the series.

## Chapters

| # | Chapter | What it covers |
|---|---|---|
| 1 | [What an agent is](chapters/01-what-is-an-agent.md) | Models, tools, the agent loop, and when a workflow is the better choice |
| 2 | [The agent loop from scratch](chapters/02-agent-loop.md) | Messages, tool calls, stop conditions, recording a run |
| 3 | [Designing tools](chapters/03-designing-tools.md) | Names, descriptions, inputs, outputs, errors the model can recover from |
| 4 | [MCP](chapters/04-mcp.md) | Connecting agents to tools and data through a standard protocol |
| 5 | [Planning and multi-step work](chapters/05-planning.md) | Decomposition, to-do lists, re-planning, verification |
| 6 | [State and memory](chapters/06-state-and-memory.md) | Short-term and long-term memory, what to persist |
| 7 | [Context engineering for agents](chapters/07-context-engineering.md) | Keeping long runs on track; compaction; prompt caching |
| 8 | [Code execution and sandboxes](chapters/08-code-execution.md) | Running model-written code safely |
| 9 | [Orchestration frameworks compared](chapters/09-frameworks.md) | One agent in LangGraph, Pydantic AI, Google ADK, Microsoft Agent Framework and your own loop |
| 10 | [Durable, long-running agents](chapters/10-durable-agents.md) | Retries, checkpoints, idempotency, durable execution with Temporal |
| 11 | [Multi-agent design](chapters/11-multi-agent.md) | Orchestrators, sub-agents, handoffs, and when it is worth it |
| 12 | [Human in the loop](chapters/12-human-in-the-loop.md) | Approval gates, pausing and resuming, escalation |
| 13 | [Background and internal agents](chapters/13-background-agents.md) | Event-triggered agents and agents for business teams |
| 14 | [Latency, quality and cost](chapters/14-latency-quality-cost.md) | Measuring the trade-offs and the levers that move them |
| 15 | [Permissions and safety](chapters/15-permissions-and-safety.md) | Prompt injection, least privilege, limits enforced in code |
| 16 | [Capstone](chapters/16-capstone.md) | One production agent with tools, memory, approvals and durability |
| 17 | [The agent system design interview](chapters/17-system-design-interview.md) | A framework and worked answers |

A combined [glossary](glossary.md) lists every term with the chapter that introduces it.

## How each chapter works

Every chapter explains the idea from zero, works through a case at one of five fictional companies, builds runnable Python step by step, shows the same task in one industry tool, and ends with interview questions and exercises.

The five companies recur across the series so that you see the same systems from several angles:

- **Helpline**: a customer-support agent for an online electronics shop.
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

Each chapter's code is in `code/chNN/`. Run scripts from the `code/` folder, for example `python -m ch02.<script>`; each chapter names its scripts. Chapters that use a framework list it in `code/chNN/requirements.txt`. Install those into a separate environment per chapter, because the frameworks' dependencies can conflict.

### Offline by default

Every example runs without a network connection or an account. Model calls go through a scripted stand-in whose behaviour is programmed, including the mistakes each chapter is about, so the output printed in the book is the output you get.

To run the same code against a real model, set `AIBOOK_LIVE=1`. Live mode uses the Anthropic Python SDK and needs credentials (an `ANTHROPIC_API_KEY`). Choose the model with `AIBOOK_MODEL`; the default is `claude-opus-5-5`. Live runs cost money, and a real model will not follow the scripted path, so the output will differ from the book's.

### Tool walkthroughs

The walkthroughs were written from each tool's documentation as of December 2026. Each chapter says whether its walkthrough code was executed for this book. Libraries that run locally (for example the MCP SDK and LangGraph) were run where possible; hosted services that need an account were not. Check the linked documentation before relying on any of it; these APIs change.

## Layout

```
04-agents/
  README.md
  PLAN.md           chapter plan used by the authors
  glossary.md
  chapters/         one Markdown file per chapter
  code/
    common/         model interface: scripted and live
    agentkit/       the small agent loop built in chapter 2
    worlds/         Helpline's order system, shared by several chapters
    chNN/           each chapter's scripts, data and exercise solutions
```

The writing guide for the series is in [`../SERIES-STYLE.md`](../SERIES-STYLE.md).
