# Retrieval and RAG: Giving Models the Right Information

Book 3 of the AI Engineering series, and the fourth one written.

This book takes a working software engineer who has never built search or used a language model to the point where they can design, build and run a retrieval system that feeds a model, and defend that design in an interview. It assumes you know Python, tests, APIs, SQL and Git. It assumes nothing about AI: every term is defined when it first appears, and you do not need to have read any other book in the series.

## Chapters

| # | Chapter | What it covers |
|---|---|---|
| 1 | [Why retrieval](chapters/01-why-retrieval.md) | What models do not know, and what RAG does about it |
| 2 | [Information retrieval from zero](chapters/02-information-retrieval.md) | Keyword search, BM25, ranking, and how to measure search |
| 3 | [Embeddings](chapters/03-embeddings.md) | What they are, and how to choose and test an embedding model |
| 4 | [Vector search](chapters/04-vector-search.md) | Approximate search, indexes, filters, where vectors live |
| 5 | [Document parsing](chapters/05-document-parsing.md) | PDFs, tables, scans, and why this step decides quality |
| 6 | [Chunking and indexing strategies](chapters/06-chunking.md) | Sizes, structure, and keeping the context a chunk needs |
| 7 | [Your first RAG pipeline](chapters/07-first-rag-pipeline.md) | End to end, measured, with every failure classified |
| 8 | [Hybrid search and reranking](chapters/08-hybrid-and-reranking.md) | Combining keyword and vector search; two-stage retrieval |
| 9 | [Query understanding](chapters/09-query-understanding.md) | Rewriting, expansion, decomposition, filter extraction |
| 10 | [Citations and provenance](chapters/10-citations.md) | Showing, and verifying, where every answer came from |
| 11 | [Agentic search](chapters/11-agentic-search.md) | Letting the model decide what to look up |
| 12 | [Knowledge graphs and GraphRAG](chapters/12-knowledge-graphs.md) | Schema design, building a graph from documents, entity resolution, Neo4j |
| 13 | [RAG over structured data](chapters/13-text-to-sql.md) | Text-to-SQL and its risks |
| 14 | [Multi-tenant search at scale](chapters/14-multi-tenant-search.md) | Permissions, freshness, cost |
| 15 | [Capstone](chapters/15-capstone.md) | A cited Q&A system, measured stage by stage |

A combined [glossary](glossary.md) lists every term with the chapter that introduces it.

## What this book leaves to the others

Calling models, prompting and structured outputs are Book 2. Agents are Book 4; chapter 11 here stays on search. Evaluation in depth is Book 5; this book measures every change on one shared question set. Running a system in production is Book 6.

## How each chapter works

Every chapter explains the idea from zero, works through a case at one of the series' fictional companies, builds runnable Python step by step, shows the same task in one industry tool, and ends with interview questions and exercises.

Most chapters use **Kvartal**, which offers search and question answering over company reports. Its corpus is in `code/corpus/kvartal/`: 20 invented interim reports from five invented companies, and 48 questions with known answers. Because every chapter measures on the same questions, you can see what each technique buys. Chapters about contracts use **Lexa**, a legal assistant. The legal examples are fictional illustrations, not legal advice.

## Running the code

You need Python 3.11 or later.

```bash
cd code
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python smoke_test.py
```

Each chapter's code is in `code/chNN/`. Run scripts from the `code/` folder, for example `python -m ch02.<script>`; each chapter names its scripts. Chapters that use a library list it in `code/chNN/requirements.txt`. Install those into a separate environment per chapter, because their dependencies can conflict.

### Offline by default

Every example runs without a network connection or an account, using two stand-ins:

- **A toy embedder** (`common/embed.py`): hashed words plus a short hand-written synonym list. It is not a real embedding model and the book says where it falls short.
- **A scripted reader** (`ragkit.reader_model`): it answers by picking one sentence from the sources it is given. If retrieval hands it the wrong passage, it gives a confident wrong answer, which is the behaviour the book needs to show.

Numbers produced with these are illustrations of a mechanism. Where a real embedding model or reranker could be run locally, the chapter reports real results next to them and says so.

To run the generation step against a real model, set `AIBOOK_LIVE=1`. Live mode uses the Anthropic Python SDK and needs credentials (an `ANTHROPIC_API_KEY`). Choose the model with `AIBOOK_MODEL`; the default is `claude-opus-5-5`. Live runs cost money and their output will differ from the book's.

### Tool walkthroughs

The walkthroughs were written from each tool's documentation as of December 2026. Each chapter says whether its walkthrough code was executed for this book. Databases and search servers (Postgres, Elasticsearch, OpenSearch, Neo4j, Typesense) were not run. Check the linked documentation before relying on any of it.

## Layout

```
03-rag/
  README.md
  PLAN.md           chapter plan used by the authors
  glossary.md
  chapters/         one Markdown file per chapter
  code/
    common/         model interface and the toy embedder
    corpus/         Kvartal's reports, facts and questions, and the script that generates them
    ragkit/         the small retrieval kit built in chapters 2 to 7
    chNN/           each chapter's scripts, data and exercise solutions
```

The writing guide for the series is in [`../SERIES-STYLE.md`](../SERIES-STYLE.md).
