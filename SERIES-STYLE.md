# AI Engineering series: writing guide for chapter authors

This guide applies to every book written after the Evals book. Each book also has a `PLAN.md` in its own folder with the chapter plan, the tools and the term ledger. Read both before writing.

## Reader

A working software engineer (backend, full-stack or data) who is new to AI. They know Python, tests, APIs, databases and Git. They do not know what a token, a prompt, a context window, an embedding, RAG, a tool call or an agent is. They are preparing for AI Engineer roles at startups that build LLM products, where shipped production work matters more than theory.

Every AI term is defined in plain words the first time a chapter uses it. If the book's term ledger says an earlier chapter introduced a term, give a one-clause reminder, not a full re-explanation. Never assume the reader has read another book in the series: when a chapter needs a concept from another book, explain it in a short self-contained section first, then say which book covers it in depth.

## Voice

- Plain, direct, concrete. Say the thing, then show it.
- Start from the simplest version that works, then add depth. Each chapter goes from zero to the level a senior engineer would discuss in a design review.
- Only content an AI Engineer needs in 2026. No history lessons, no filler, no motivational padding, no "in today's fast-moving world".
- Prefer a specific example over a general statement. Use real numbers in examples.
- No hype words, no rhetorical questions as headings, no sentences that set up a reveal. Be honest about what is hard and what is unsettled.
- Second person ("you"). British or American spelling is fine; be consistent within a chapter.
- Do not invent statistics, studies, quotes, prices or product features. A fact about a tool, a provider or the industry must be something you verified (give the source and the date) or be clearly marked as the book's own illustration. Numbers that come from the book's scripted examples are illustrations: say so once where they first appear.
- Do not claim what "most companies" or "interviewers" do unless you have a source.

## What goes in a chapter

The chapter plan lists the sub-topics each chapter **must** cover. They were chosen by three tests: the topic appears in the job postings the series is based on, or a technical interview would plausibly probe it, or a later chapter needs it. Cover every listed sub-topic. You may add a sub-topic only if it passes one of those tests; leave out anything that is merely interesting.

## Chapter structure

Each chapter is one Markdown file, `chapters/NN-slug.md`. The body, from the title through the Summary, is 4,000–5,000 words of prose (code blocks not counted). Terms, interview questions and exercises come on top of that. In this order:

1. `# Chapter N: Title`
2. `## What you will learn`: 3 to 6 bullets.
3. Body sections (`##`), building from zero to depth: the idea, then the mechanics, then the trade-offs and failure modes.
4. A `## Case:` section using the running company the plan assigns. A realistic situation with a problem, the approach, the numbers and the outcome. It may be woven through the chapter instead of sitting in one section, as long as it is clearly labelled.
5. Code: runnable Python, built step by step in the text. Show the important parts inline with the output they print; keep full files in `code/chNN/`.
6. `## Tool walkthrough: <tool>`: the same task done with the assigned industry tool, presented as one swappable option. See the tool rules.
7. `## Common mistakes`: the errors practitioners actually make.
8. `## Summary`: a short recap.
9. `## Terms introduced`: one line per term this chapter is the first in the book to define, in exactly this format:
   `- **term**: one-sentence definition.`
10. `## Interview questions`: 6 to 8 questions of the kind an AI startup asks, each followed by a model answer of a few sentences.
11. `## Exercises`: 3 to 5 hands-on exercises. Put a solution for each in `code/chNN/solutions/` and say so.

## Running companies (fictional)

Use these and keep their details consistent. Do not use real company names for case scenarios.

- **Helpline**: a customer-support assistant for an online electronics shop. Answers questions about orders, refunds, shipping and warranties; in agent form it looks up orders and issues refunds through tools.
- **Lexa**: a legal assistant that answers questions over contracts and case files, with citations to the source passages. Reviewed by practising lawyers.
- **Journa**: a clinical note-taker that turns a doctor–patient conversation transcript into a structured medical record (symptoms, medications, plan).
- **Kvartal**: search and question answering over company earnings calls and financial filings.
- **Buildr**: an agent that builds and edits web apps from chat instructions, running the code it writes.

Helpline's shop policy is fixed across the whole series. Use exactly these facts:

- Returns within 30 days of delivery. Opened items have a 15% restocking fee; unopened items are refunded in full.
- Refunds arrive within 5 business days. Refunds over $200 need a human agent's approval.
- Standard shipping: 3–5 business days, $4.99, free on orders over $50. Express: 1–2 business days, $14.99. US and Canada only.
- Warranty: 12 months against defects. Accidental damage is not covered.
- Orders can be cancelled or re-addressed only while "processing". Customers see order status under Account > Orders. Prices are in US dollars.

## Code rules

- Python 3.11. Standard library plus `pytest` and `pydantic`. Add another dependency only when the chapter's topic requires it, and list it in `code/chNN/requirements.txt`.
- Shared code already exists in the book's `code/` folder. **Read it before writing. Do not modify it.** The book's `PLAN.md` describes it.
- Your chapter's code lives in `code/chNN/` (plus `code/chNN/solutions/` and `code/chNN/data/`). Scripts are run from the `code/` folder as `python -m chNN.script_name`. Add an empty `__init__.py` to your folders.
- **Everything must run offline** with the scripted model, with deterministic output. Script the model so the system has realistic, deliberate flaws where the chapter needs something to go wrong. Wrap models with `get_model(...)` so the same code runs against a real model when `AIBOOK_LIVE=1`.
- **Run every script you write** and paste the real output into the chapter. Never show output you did not get. If something cannot be run here, say so in the text.
- Keep code short and readable: type hints, small functions, comments only where the reason is not obvious.
- Sample data is realistic and varied, not three toy rows, but small enough to read.
- If you need packages beyond the core ones, create a virtual environment outside the book folder (the launch message gives the path) and install there. Do not install into the system Python.
- Before you finish, delete `__pycache__`, `.pytest_cache` and any generated output files from your chapter folders, so a reader's first run matches the chapter.
- Other authors are writing other chapters of this book at the same time. Touch only your own chapter files and `code/chNN/` folders.

## Tool walkthrough rules

The tools are libraries and hosted products whose APIs change.

- Before writing tool code, check the tool's current official documentation on the web. Write only API calls you saw in the documentation, and give the documentation URL and the date you checked.
- For Anthropic (Claude) SDK code, load the `claude-api` skill and follow its reference files; do not write Anthropic API calls from memory.
- If the tool is a library that can run locally without an account (for example with a fake or test model), install it in your virtual environment, run the walkthrough and say that you ran it, with the version. Otherwise state plainly that the code was written from the documentation and was not executed for this book.
- If you cannot reach the documentation, describe the workflow in words and do not write API code from memory.
- Always tie the tool back to the plain-Python version: which part of your own code the tool replaces, and what it adds.
- Present the tool as one option. Name one or two alternatives in a sentence.
- Never put a real API key, or anything that looks like one, in code or text.

## What to hand back

When you finish, report: the files you wrote, the word count of each chapter body, which scripts you ran and whether they passed, the documentation URLs you checked for the tool walkthrough and whether you executed the tool code, and anything you could not verify.
