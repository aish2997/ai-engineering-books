# Chapter 9: Query understanding

**What you will learn**

- Why the message a user types is often a poor search query, and the five ways to turn it into a better one: rewriting, expansion, HyDE, decomposition and filter extraction.
- How to rewrite a conversational follow-up into a standalone question, and what goes wrong when the rewrite is wrong.
- How to search with several phrasings or sub-questions and merge the results.
- How to route a message to the right index, to SQL, or to no retrieval at all.
- What a search engine's own typo tolerance and synonym lists give you without any model call.
- How to measure each technique by question kind, including the questions it makes worse, and what each one costs.

Everything so far in this book has improved the index: better parsing, better chunks, better ranking. This chapter works on the other input to search, the query. The work happens between the user pressing Enter and the first search call, and it is called **query understanding**.

All code is in `code/ch09/`. Run the scripts from the `code/` folder. The steps that would call a language model call a scripted one instead, so the output below is what you get when you run the code. Section "What the scripted models stand for" says exactly what was programmed into them. Every number in this chapter comes from those scripted models and the book's small fictional corpus. They illustrate mechanisms; they are not measurements of a real system.

## The user's words are not the best search query

Search matches the query against the documents. Whatever kind of search you run, it can only work with what the query contains. A user's message tends to fall short in a small number of ways:

- **It depends on the conversation.** "And the quarter before?" has no company, no metric and no year in it.
- **It uses different words from the documents.** "How much did Brenna sell" against a report that says "turnover".
- **It is messy.** Typos, abbreviations, shorthand: "nordholm gm q3 2025".
- **It asks several things at once.** "Compare Nordholm and Solvik on margins" needs two passages from two reports, and no single passage resembles the whole question.
- **It contains constraints, not topics.** "In Q2 2025" is not something to match loosely against text. It is a condition: only the second-quarter report will do.
- **It does not need this search at all.** "Thanks" needs nothing. "Which company had the highest average margin?" needs a calculation over a table, not five passages.

Each of these has its own fix. The fixes share a shape: a small, cheap model call (or a piece of plain code) that reads the message and produces something better to search with. They also share a risk. Every one of them puts a model's guess between the user and the index, and a wrong guess makes search worse than doing nothing. So this chapter measures each technique twice: where it helps, and where it hurts.

### The baseline and the question sets

The baseline is the keyword search from chapter 2: BM25, which scores a chunk by the query words it contains, weighted by how rare each word is. A chunk is one piece of a document, as cut in chapter 6. The corpus is Kvartal's 20 fictional interim reports, cut into 120 chunks. The measures are the ones used throughout the book: **recall@5** is the share of questions for which a correct chunk is among the top five results, and **MRR** (mean reciprocal rank) averages 1 divided by the rank of the first correct chunk, so 1.0 means always first and 0.5 means second on average.

The shared question set has 45 answerable questions of three kinds: `event` (worded differently from the report), `figure` (the report's own vocabulary) and `paraphrase` (deliberately different vocabulary). This chapter adds three small sets in `code/ch09/data/`:

- `followups.jsonl`: 12 conversations, each ending in a follow-up such as "And the quarter before?", with the report section that answers it.
- `messy.jsonl`: 8 queries with typos and abbreviations.
- `comparisons.jsonl`: 8 questions that need two or three report sections each. For these, recall@5 is the share of the needed sections found in the top five.

Keyword search is the baseline here because it is the simplest retriever in the book and it makes the vocabulary problem easy to see. If your system already uses the hybrid search of chapter 8, some of the gains below will be smaller, because an embedding model closes part of the vocabulary gap by itself. The method stays the same: measure on your own questions, with your own retriever.

## Case: Kvartal's analysts stop asking complete questions

Kvartal, the company that offers search and question answering over earnings reports, ships a chat interface. Within a week the logs show a pattern nobody tested for. The first question in a session is complete: "What was Nordholm's gross margin in the third quarter of 2025?" The second is "And the quarter before?" The third is "compare Nordholm and Solvik on margins".

The pipeline searches with the message as typed. On the 12 follow-ups in this chapter's set, recall@5 is 0.00: not one finds the right report section. On the 8 comparison questions it is 0.62, so on average more than a third of the passages needed for an answer never reach the model. The answering model does what chapter 7 showed it does: it answers anyway, from whatever it was given.

The rest of the chapter fixes this one step at a time and ends with one pipeline that combines the steps.

## Rewriting: from a message to a standalone question

**Query rewriting** is a model call that turns the user's latest message into a better search query without changing what is being asked. Its most important job in a chat product is producing a **standalone question**: one that can be understood, and searched, with no knowledge of the conversation. The same call can fix typos and expand abbreviations, since both need the same judgement about what the user meant.

The prompt gives the model the conversation and tells it what not to do:

```python
REWRITE_SYSTEM = (
    "Rewrite the user's latest message as one standalone search question. Resolve references such as "
    "'it', 'then' and 'the quarter before' from the conversation, expand abbreviations and fix typos. "
    "Do not answer the question and do not add facts that are not in the conversation. "
    "Reply with the question only."
)

def rewrite_prompt(question: str, history: History = ()) -> str:
    turns = "\n".join(f"{role}: {text}" for role, text in history) or "(none)"
    return f"Conversation so far:\n{turns}\n\nLatest message: {question}"

def rewrite(model: Model, question: str, history: History = ()) -> str:
    return model.complete(rewrite_prompt(question, history), system=REWRITE_SYSTEM).text.strip()
```

The two prohibitions matter. A model asked to "improve" a question will sometimes answer it instead, or add a detail it believes to be true ("...of 2025, when margins were under pressure"). Both put invented words into your search query.

There is a cheaper alternative that needs no model: search with the whole conversation glued together. `ch09/followups.py` runs all three on three of the follow-ups:

```text
$ python -m ch09.followups
f01  conversation: What was Nordholm's gross margin in the third quarter of 2025?
     follow-up:    And the quarter before?
     wanted:       NORD-2025-Q2, Costs and margins
     raw        top hit SOLV-2025-Q2#highlights-1            recall@5 0
     glued      top hit NORD-2025-Q3#costs-and-margins-1     recall@5 1
     rewritten  top hit NORD-2025-Q2#costs-and-margins-1     recall@5 1
     rewrite:      What was Nordholm's gross margin in the second quarter of 2025?

f04  conversation: What was Kaldera's gross margin in the third quarter of 2025?
     follow-up:    How many employees did it have then?
     wanted:       KALD-2025-Q3, Costs and margins
     raw        top hit SOLV-2025-Q1#costs-and-margins-1     recall@5 0
     glued      top hit KALD-2025-Q3#costs-and-margins-1     recall@5 1
     rewritten  top hit KALD-2025-Q3#costs-and-margins-1     recall@5 1
     rewrite:      How many employees did Kaldera have at the end of the third quarter of 2025?

f08  conversation: What was Nordholm's gross margin in the third quarter of 2025? / And Vintra's?
     follow-up:    And the quarter before?
     wanted:       VNTR-2025-Q2, Costs and margins
     raw        top hit SOLV-2025-Q2#highlights-1            recall@5 0
     glued      top hit VNTR-2025-Q3#costs-and-margins-1     recall@5 1
     rewritten  top hit NORD-2025-Q2#costs-and-margins-1     recall@5 0
     rewrite:      What was Nordholm's gross margin in the second quarter of 2025?
```

Three things to read from this.

Gluing the conversation on works when the follow-up stays on the same report (f04), and half-works otherwise. For f01 it puts the third-quarter chunk first, because the conversation says "third quarter" and the follow-up says only "the quarter before". The right chunk is in the top five, but the old topic outranks the new one, and that gets worse as the conversation grows. Arithmetic on periods ("before", "next", "a year earlier") needs something that understands the sentence.

The rewrite gets f01 and f04 right, and the rewritten question is also a good thing to show in the interface and to pass to the answering model.

The rewrite gets f08 wrong. After two turns, the scripted rewriter resolved "the quarter before" against the first company in the conversation, not the most recent one. The result is a fluent, plausible, standalone question about the wrong company, and retrieval dutifully finds the wrong report. The glued version, crude as it is, still has the right chunk in its top five. A rewriting error is silent: nothing downstream can know that the question changed. Two habits limit the damage. Log the original message and the rewrite side by side for every request. And show the user the question you searched for ("Searching for: Nordholm's gross margin, Q2 2025"), so they can catch it.

Over the full sets (the table is in "Measuring everything together" below): follow-ups go from recall@5 0.00 to 0.92 with rewriting, against 0.67 for gluing; messy queries from 0.50 to 1.00. On the shared paraphrase questions recall@5 goes from 0.33 to 1.00, for a modest reason: the rewriter expands "Q2 2025" to "the second quarter of 2025", which is how the reports' titles are written.

## Expansion: several phrasings, merged

Rewriting produces one better query. **Query expansion** adds alternatives: synonyms, or whole rephrasings, so that at least one of them uses the documents' words. The classic form appends synonyms to the query. The form that is common with language models is **multi-query retrieval**: ask the model for a few rephrasings, run one search per phrasing, and merge the result lists.

```python
EXPAND_SYSTEM = (
    "Write up to three alternative phrasings of the search question, one per line, using the words a "
    "company's interim report would use. Keep every name, period and number unchanged."
)
```

For "How much did Nordholm sell in Q2 2025?" the scripted expander returns "what was Nordholm's revenue in the second quarter of 2025?", "what were Nordholm's net sales in the second quarter of 2025?" and "what was Nordholm's turnover in the second quarter of 2025?". The five companies in the corpus use five different words for sales, and the model does not know which company uses which, so it tries several.

Merging uses reciprocal rank fusion (RRF) from chapter 8: a chunk earns 1/(60 + rank) from every list it appears in, and the totals decide the order. Scores from different queries are not comparable, but ranks are.

```python
def expanded(self, q: Question, query: str | None = None, where: dict[str, Any] | None = None) -> list[Hit]:
    """Multi-query retrieval: search the question and each rephrasing, merge with RRF."""
    query = query or q["question"]
    queries = [query] + [v for v in expand(self.m.expander, query) if v != query]
    return rrf([self.kv.search(text, POOL, where) for text in queries])
```

The original question stays in the list. If the rephrasings drift, the user's own words still get a vote.

Expansion raises event questions from recall@5 0.80 to 0.90 and paraphrase questions from 0.33 to 1.00, and makes nothing worse on this set. Its characteristic failure, which this corpus is too small to show, is drift: an alternative that swaps in a more common word pulls in chunks about that word from all over the corpus. That is why the prompt says to keep names, periods and numbers unchanged, and why `test_ch09.py` checks it.

Expansion does nothing for follow-ups (0.00 before and after). Three rephrasings of "And the quarter before?" are three more queries with no company in them. Order matters: rewrite first, then expand.

## HyDE: searching with a made-up answer

A question and its answer are written differently. "What did the walkout by Brenna's warehouse staff cost in lost sales?" shares few words with "A two-week strike by warehouse workers in September disrupted deliveries and reduced turnover by an estimated DKK 140 million." **HyDE** (hypothetical document embeddings) uses that observation: ask a model to write a plausible answer, without sources, and search with that text. The invented answer is in the documents' voice, so it lands nearer the real passage than the question does. The name comes from its use with embedding search, the vector search of chapter 3, but the idea applies to any retriever, and here it runs on keyword search.

```python
HYDE_SYSTEM = (
    "Write one or two sentences that could appear in a company's interim report and that would answer "
    "the question. You do not have the report. Invent plausible details where you need them."
)
```

The details will be wrong. That is expected: the hypothetical is thrown away after the search and never shown to anyone. What matters is whether the wrong details do harm on the way. `ch09/hyde_demo.py` shows one question HyDE helps and two it hurts, and passes the top hit to the book's offline reader to show the consequence:

```text
$ python -m ch09.hyde_demo
Q: What did the walkout by Brenna's warehouse staff cost in lost sales?   (answer: DKK 140 million, in BREN-2025-Q3)
   hypothetical: The strike by warehouse workers reduced Brenna's sales by an estimated DKK 100 million in the third quarter.
   search by question  recall@5 1  top 3: NORD-2025-Q2/Highlights, KALD-2025-Q2/Highlights, BREN-2025-Q3/Highlights
      reader, given the top hit only: A fire at the foundry in Västerås on 14 May stopped casting for nineteen days and cost an estimated SEK 85 million in lost output. [NORD-2025-Q2#highlights-1]
   search by HyDE      recall@5 1  top 3: BREN-2025-Q3/Highlights, BREN-2025-Q2/Highlights, BREN-2025-Q3/Outlook
      reader, given the top hit only: A two-week strike by warehouse workers in September disrupted deliveries and reduced turnover by an estimated DKK 140 million. [BREN-2025-Q3#highlights-1]

Q: What was Nordholm's gross margin in the first quarter of 2025?   (answer: 38.5 percent, in NORD-2025-Q1)
   hypothetical: Nordholm's gross margin for the first quarter of 2025 was 39.1 percent.
   search by question  recall@5 1  top 3: NORD-2025-Q1/Costs and margins, NORD-2025-Q1/Questions and answers, NORD-2025-Q2/Costs and margins
      reader, given the top hit only: The gross margin was 38.5 percent. [NORD-2025-Q1#costs-and-margins-1]
   search by HyDE      recall@5 1  top 3: NORD-2025-Q3/Costs and margins, NORD-2025-Q1/Costs and margins, NORD-2025-Q2/Costs and margins
      reader, given the top hit only: The gross margin was 39.1 percent. [NORD-2025-Q3#costs-and-margins-1]

Q: How much did Brenna sell in Q2 2025?   (answer: DKK 9,183 million, in BREN-2025-Q2)
   hypothetical: Brenna's net sales for the second quarter of 2025 amounted to 1,250 million, an increase compared with the previous quarter.
   search by question  recall@5 0  top 3: BREN-2025-Q1/Introduction, BREN-2025-Q2/Introduction, BREN-2025-Q3/Introduction
      reader, given the top hit only: Brenna Retail (BREN) makes its money from grocery stores and online grocery delivery. [BREN-2025-Q1#introduction-1]
   search by HyDE      recall@5 0  top 3: NORD-2025-Q3/Highlights, NORD-2025-Q2/Highlights, NORD-2025-Q4/Highlights
      reader, given the top hit only: Net sales for the third quarter amounted to SEK 2,209 million. [NORD-2025-Q3#highlights-1]
```

The first question is HyDE working. "Strike" and "warehouse workers" are the report's words; the invented DKK 100 million does no harm because no report contains that figure.

The second is the failure that gives HyDE its reputation. The question already used the report's vocabulary, and plain search put the right chunk first. The hypothetical added one new thing, an invented figure, and 39.1 percent is Nordholm's real gross margin in a different quarter. A number is a rare term, rare terms carry the most weight in keyword search, and the third-quarter chunk moved to rank 1. The reader, given that chunk, reports 39.1 percent for the first quarter, with a citation. The invented figure came back as a sourced answer.

The third is a vocabulary collision. The model guessed that a company's sales are called "net sales". Nordholm's are. Brenna's are called "turnover". The hypothetical for a Brenna question retrieves three Nordholm chunks.

On the full shared set: event questions go from recall@5 0.80 to 1.00 and MRR 0.71 to 1.00; figure questions keep recall@5 1.00 but MRR falls from 1.00 to 0.73, because all five first-quarter margin questions drop to rank 2; paraphrase questions reach 0.93, one short of what rewriting or expansion achieves.

When HyDE helps and when it hurts follows from these three cases:

- It helps when the question and the documents are worded differently and the answer is a description (an event, a reason, a policy).
- It hurts when the answer is a specific figure, name, date or identifier, because the model must invent one, and an invented specific can match a real one somewhere else in the corpus. Financial and legal corpora are full of such specifics.
- It hurts when the question was already a good query. Then the hypothetical can only add noise.
- It adds the latency of generating a sentence or two before the search can start, which is more output than a rewrite.

Two mitigations are cheap. Search with the question and the hypothetical and fuse the two lists (`hyde_plus_question`): on this set that removes all five regressions (figure MRR back to 1.00) but gives up most of the gain on events (recall@5 0.85). Or strip the invented specifics from the hypothetical before searching; exercise 2 does this for numbers. Neither is free of trade-offs, which is the usual situation with HyDE: treat it as something to try on your question set, not a default.

## Decomposition: one question, several searches

"Compare Nordholm and Solvik on gross margin in the third quarter of 2025" needs two chunks from two reports. A single search with that sentence splits its top five between the two companies and several quarters, and often finds only one of the two. **Query decomposition** is a model call that splits a multi-part question into sub-questions that are each standalone; each is searched separately, and the results are merged.

```python
DECOMPOSE_SYSTEM = (
    "If the question asks about more than one company, period or fact, split it into standalone "
    "sub-questions, one per line. Each sub-question must make sense on its own. "
    "If it asks one thing, return it unchanged."
)
```

The merge is different from expansion's. With rephrasings, the lists are votes on the same question, and RRF rewards agreement. With sub-questions, the lists answer different questions and should not agree; every list must be represented in the final top five. So the merge is a round robin: the first hit of each list, then the second of each.

```python
def decomposed(self, q: Question) -> list[Hit]:
    subs = decompose(self.m.decomposer, q["question"])
    return interleave([self.kv.search(sub, POOL) for sub in subs])
```

On the comparison set, recall@5 goes from 0.62 to 0.88. The remaining misses are the comparison about sales ("Which sold more in Q2 2025, Nordholm or Brenna?"): its sub-questions still say "sell", which the reports do not. Expanding each sub-question brings the set to 0.94. Techniques compose, in order: split, then fix each part's vocabulary.

Now the cost of running the decomposer on questions that did not need it. The shared set has two questions with a comma and an "and":

```text
['Which customer signed a long-term electricity contract with Solvik?', 'For how much energy?']
```

The second sub-question is a fragment. Searched on its own, "For how much energy?" returns chunks about nothing in particular, and the round robin gives those chunks every second slot in the top five. The right chunk for this question drops from rank 2 to rank 3. On a five-slot budget this is survivable; the general problem is that a bad split replaces half of a good result list with noise. Three defences: tell the model to return single questions unchanged (the prompt does), gate the step so that obviously single questions never reach it, and check that each sub-question stands alone before using the split (exercise 3).

Decomposition as described here plans all the searches up front. Some questions cannot be planned that way, because the second search depends on what the first one found ("which company's margin improved most, and what reason did its management give?"). That is agentic search, the subject of chapter 11.

## Filter extraction: constraints are not keywords

In "How much did Kaldera sell in Q2 2025?", three of the words are not topics. "Kaldera", "Q2" and "2025" identify one report out of twenty. Leaving them in the query text and hoping they match is fragile: the report's title says "second quarter", not "Q2", so keyword search gives the constraint no weight at all.

Chapter 4 introduced the metadata filter: a condition on stored fields (company, year, quarter) applied alongside the search. **Self-querying**, also called filter extraction, is a model call that reads the question and produces that filter as structured data:

```python
FILTER_SYSTEM = (
    "Extract search filters from the question as JSON with the keys ticker (one of NORD, VNTR, SOLV, BREN, "
    "KALD, or null), year (a number or null) and quarter (Q1 to Q4, or null). In the list 'inferred', name "
    "every key whose value the question does not state outright. Reply with JSON only."
)
```

The prompt lists the allowed values, because the model cannot know your tickers. It also asks the model to flag guesses, for a reason the next output makes clear.

```text
$ python -m ch09.filters_demo
Q: How much did Kaldera sell in Q2 2025?   (in KALD-2025-Q2)
   extracted: {'ticker': 'KALD', 'year': 2025, 'quarter': 'Q2', 'inferred': []}
   no filter  5 hits, recall@5 0, reciprocal rank 0.00
   strict     5 hits, recall@5 1, reciprocal rank 0.50
   safe       5 hits, recall@5 1, reciprocal rank 0.50
   safe filter used: {'ticker': 'KALD', 'quarter': 'Q2', 'year': 2025}

Q: How big was Brenna's workforce at the end of 2025?   (in BREN-2025-Q4)
   extracted: {'ticker': 'BREN', 'year': 2025, 'quarter': 'Q4', 'inferred': ['quarter']}
   no filter  5 hits, recall@5 1, reciprocal rank 0.25
   strict     5 hits, recall@5 1, reciprocal rank 1.00
   safe       5 hits, recall@5 1, reciprocal rank 0.25
   safe filter used: {'ticker': 'BREN', 'year': 2025}

Q: By how much did Nordholm put up its prices in the summer?   (in NORD-2025-Q3)
   extracted: {'ticker': 'NORD', 'year': None, 'quarter': 'Q2', 'inferred': ['quarter']}
   no filter  5 hits, recall@5 1, reciprocal rank 0.33
   strict     5 hits, recall@5 0, reciprocal rank 0.00
   safe       5 hits, recall@5 1, reciprocal rank 0.50
   safe filter used: {'ticker': 'NORD'}

Q: Who takes over as the boss of Vintra in 2026?   (in VNTR-2025-Q3)
   extracted: {'ticker': 'VNTR', 'year': 2026, 'quarter': None, 'inferred': []}
   no filter  5 hits, recall@5 1, reciprocal rank 1.00
   strict     0 hits, recall@5 0, reciprocal rank 0.00
   safe       5 hits, recall@5 1, reciprocal rank 1.00
   safe filter used: {'ticker': 'VNTR'}
```

The first question is the technique working: the filter leaves six chunks, all from the right report, and the right one is found.

The third and fourth show why a filter is the most dangerous step in this chapter. Every other technique changes the ranking; a filter removes candidates. The model guessed that "the summer" means the second quarter. The price rise happened on 1 July and is in the third-quarter report, which the filter excluded, so the right chunk cannot be retrieved at any rank. And "in 2026" in the Vintra question is the year the event takes effect, not the year of the report that announces it; a filter on `year = 2026` matches nothing, and the user gets an empty result for a question plain search answered at rank 1.

`safe_where` in `ch09/retrievers.py` applies three rules:

```python
def safe_where(self, question: str) -> dict[str, Any]:
    """Keep only filters the question states outright and the corpus can satisfy."""
    raw = extract_filters(self.m.filters, question)
    inferred = set(raw.get("inferred") or [])
    where: dict[str, Any] = {}
    if raw.get("ticker") and "ticker" not in inferred:
        where["ticker"] = raw["ticker"]
    if raw.get("quarter") in CORPUS_QUARTERS and "quarter" not in inferred:
        where["quarter"] = raw["quarter"]
    if raw.get("year") in CORPUS_YEARS and "year" not in inferred:
        where["year"] = raw["year"]
    return where
```

Use a value as a hard filter only if the question states it. Validate every value against what the index actually contains. And if the filtered search returns nothing, search again without the filter. The price is visible in the second question: the strict filter, whose guess of Q4 for "the end of 2025" was right, puts the answer at rank 1, and the safe one leaves it at rank 4. Exercise 1 recovers most of that by using an inferred value as a boost instead of a filter.

There is one more failure, on the comparison set. A question that names two companies yields one `ticker`, and filtering on it removes the other company entirely. Filters belong after decomposition, applied to each sub-question.

Whatever the model extracts, one kind of filter must never come from it: who is allowed to see what. Access filters are built by the server from the authenticated user, as chapter 14 covers.

## Routing: which index, or none

Not every message should reach the report index. **Query routing** is the step that decides where a message goes. For Kvartal there are three destinations:

- `reports`: search the interim reports for a stated fact. Everything in this chapter so far.
- `sql`: the answer is a computation over many rows ("which company had the highest average operating margin in 2025?"). No passage contains it. Chapter 13 builds this path.
- `none`: no lookup is needed. "Thanks", "put that in a table", "what does gross margin mean?". Running retrieval for these costs time and puts five irrelevant chunks in front of the answering model, which may then feel obliged to use them.

In a larger product the list also includes different corpora (filings versus news versus internal research), each with its own index.

A router is a classifier, and it can be a model call with a one-word answer, a set of rules, or a small trained classifier. The scripted one here is rules, and it has the flaw rules have:

```text
$ python -m ch09.route_demo
reports  What was Kaldera's gross margin in the third quarter of 2025?
reports  How much did Brenna sell in Q4 2025?
reports  Who takes over as the boss of Vintra in 2026?
sql      Which company had the highest average operating margin in 2025?
sql      Rank the five companies by headcount at the end of 2025.
sql      What was the total capex across all companies in Q2 2025?
none     What does gross margin mean?
none     Thanks, that's all for now.
none     Can you put that in a table?
sql      What was Nordholm's average selling price increase in the summer?   <-- should be reports
reports  How many employees did Solvik have at the end of 2025?
none     What is the difference between operating profit and operating margin?

11 of 12 routed correctly
```

"Average" sent a question about one stated fact to SQL. A routing error is costly in the same way a filter error is: the right source is never consulted. Two design choices soften it. Make the routes non-exclusive where you can, so that an uncertain message goes to both report search and SQL and the answering step uses whichever returned something. And make `reports` the default, since a wasted search is cheaper than a missing one. Measure the router as you would any classifier: a labelled set of messages, accuracy per route, and a look at each confusion.

## The cheap alternative: typo tolerance and synonyms in the engine

Some of what the rewriter and expander do can be done inside the search engine with no model call, no added latency worth mentioning, and no per-query cost.

**Typo tolerance** means the engine matches a query word to indexed words within a small edit distance: "margn" finds "margin". It works by looking the misspelt word up against the index's own vocabulary, so it can only correct towards words that exist in your documents.

A **synonym list** is a table you maintain: "sell, sales, revenue, turnover" are to be treated as the same word. The engine applies it to the query, or to the documents at indexing time.

Exercise 4's solution implements both in about forty lines on top of the BM25 index (one-edit correction for words of four letters or more, and a list of eight synonym groups) and compares them with the model steps:

```text
$ python -m ch09.solutions.ex4_engine_side
'Vintra gross margn Q1 2025' -> 'vintra gross gm margin q1 first 2025'
'How much did Brenna sell in Q2 2025?' -> 'brenna sell revenue sales sold turnover q2 second 2025'
'Kaldera headcount EOY 2025' -> 'kaldera headcount employees staff workforce eoy 2025'

                                    event (20)       figure (10)   paraphrase (15)         messy (8)
                                recall@5   MRR    recall@5   MRR    recall@5   MRR    recall@5   MRR
baseline (BM25)                     0.80  0.71        1.00  1.00        0.33  0.08        0.50  0.42
synonyms + typo tolerance           0.80  0.68        1.00  1.00        1.00  0.75        0.88  0.70
rewrite (model)                     0.80  0.71        1.00  1.00        1.00  0.35        1.00  0.90
expansion (model)                   0.90  0.81        1.00  1.00        1.00  0.35        0.50  0.42
```

On the paraphrase questions the synonym list beats both model steps on rank (MRR 0.75 against 0.35), because it was written by someone who knows which words these reports use. It does nothing for the event questions, where the vocabulary gap is open-ended ("blaze" for "fire", "walkout" for "strike") and nobody wrote those pairs down. On the messy queries it fixes the typos and misses "EOY", which is not a misspelling of anything.

That is the division of labour. A synonym list covers the known, stable vocabulary of your domain, cheaply and predictably, and needs a person to maintain it. A model covers the long tail and the conversation. Start with the list. Then measure what a model step adds on top of it, not on top of nothing.

Typo tolerance has its own trap, which matters for financial and legal text: a number or an identifier is not a typo of a neighbouring number. "2024" is one edit from "2025". The exercise solution refuses to correct numbers for that reason, and you should check how your engine treats them.

## What each step costs

Each technique adds a model call before the search, and some multiply the searches. `ch09/costs.py` counts both:

```text
$ python -m ch09.costs
Per question, averaged over the 45 shared questions
                           model calls  tokens in tokens out  searches
baseline                           0.0          0          0       1.0
rewritten                          1.0        102         15       1.0
expanded                           1.0         61         38       3.1
hyde                               1.0         63         23       1.0
hyde_plus_question                 1.0         63         23       2.0
decomposed                         1.0         69         14       1.0
safe_filter                        1.0         88         17       1.0
combined                           3.1        258         71       3.1

Rewrite cache over 400 requests: 44 model calls, 356 served from the cache (89%)
```

The token counts are tiny next to the answering call, which reads thousands of tokens of sources. Money is rarely the problem. Latency is: these calls run before retrieval can start, in series with everything else, and the user is waiting. Three practical points:

- **Use a small, fast model.** These are short, constrained tasks. Output length drives latency, which is one reason HyDE (sentences) costs more than rewriting (one line) or filter extraction (a few fields).
- **Do it in one call, or in parallel.** Rewriting, filter extraction and routing all read the same input. One call that returns a structured object with the standalone question, the filters and the route costs one round trip instead of three. Steps that must stay separate can run concurrently. Expansion's extra searches can run concurrently too.
- **Cache.** A rewrite is a pure function of the instructions, the conversation and the message. The `Cached` wrapper in `ch09/costs.py` keys on the system prompt and the whitespace- and case-normalised prompt. On a simulated day of 400 requests, in which a few questions are asked far more often than the rest (the traffic is invented), 89% of rewrites never reach the model. First messages in a session cache well. Follow-ups cache poorly, because the conversation is part of the key.

And skip steps that cannot help: a first message with no history and no pronoun does not need conversational rewriting; a question that names one company does not need the decomposer.

## Measuring everything together

`ch09/compare_all.py` runs every technique on every set:

```text
$ python -m ch09.compare_all
Shared questions
                                    event (20)       figure (10)   paraphrase (15)
                                recall@5   MRR    recall@5   MRR    recall@5   MRR
baseline (BM25)                     0.80  0.71        1.00  1.00        0.33  0.08
rewrite                             0.80  0.71        1.00  1.00        1.00  0.35
expansion (multi-query)             0.90  0.81        1.00  1.00        1.00  0.35
HyDE                                1.00  1.00        1.00  0.73        0.93  0.56
HyDE + question                     0.85  0.79        1.00  1.00        1.00  0.67
decomposition                       0.80  0.70        1.00  1.00        0.33  0.08
filters, strict                     0.80  0.73        1.00  1.00        1.00  0.52
filters, safe                       0.80  0.78        1.00  1.00        1.00  0.27
combined                            0.90  0.80        1.00  1.00        1.00  0.38

This chapter's sets
                                follow-up (12)         messy (8)    comparison (8)
                                recall@5   MRR    recall@5   MRR    recall@5   MRR
baseline (BM25)                     0.00  0.00        0.50  0.42        0.62  0.31
history glued on                    0.67  0.43        0.50  0.42        0.62  0.31
rewrite                             0.92  0.82        1.00  0.90        0.69  0.32
expansion (multi-query)             0.00  0.00        0.50  0.42        0.62  0.31
decomposition                       0.00  0.00        0.50  0.42        0.88  0.60
decomposition + expansion           0.00  0.00        0.50  0.42        0.94  0.61
combined                            0.92  0.82        1.00  0.94        0.94  0.61
```

Averages hide the questions a technique breaks, so `ch09/changes.py` lists them, comparing each question's reciprocal rank with the baseline across all 73 questions:

```text
$ python -m ch09.changes
rewrite: better on 27, worse on 0, unchanged on 46
expansion: better on 20, worse on 0, unchanged on 53
HyDE: better on 21, worse on 5, unchanged on 47
   worse: NORD-2025-Q1-gm, VNTR-2025-Q1-gm, SOLV-2025-Q1-gm, BREN-2025-Q1-gm, KALD-2025-Q1-gm
HyDE + question: better on 18, worse on 0, unchanged on 55
decomposition: better on 4, worse on 2, unchanged on 67
   worse: SOLV-2025-Q3-event, c08
filters, strict: better on 26, worse on 5, unchanged on 42
   worse: NORD-2025-Q3-event, VNTR-2025-Q3-event, c01, c05, c08
filters, safe: better on 19, worse on 2, unchanged on 52
   worse: c01, c05
combined: better on 40, worse on 1, unchanged on 32
   worse: c08
```

(The comparison question `c08` counts as "worse" for a bookkeeping reason: the baseline found one of its two sections at rank 1 and missed the other; the split finds both, at ranks 2 and 3. Its recall@5 went from 0.5 to 1.0. For multi-source questions, recall is the number to read.)

The `combined` retriever is the chapter's pipeline, in the order the sections argued for:

```python
def combined(self, q: Question) -> list[Hit]:
    """Rewrite, split if needed, then for each part: safe filters and multi-query search."""
    standalone = rewrite(self.m.rewriter, q["question"], q.get("history", []))
    subs = decompose(self.m.decomposer, standalone) if _looks_multi_part(standalone) else [standalone]
    lists = []
    for sub in subs:
        where = self.safe_where(sub)
        lists.append(self.expanded(q, query=sub, where=where) or self.expanded(q, query=sub))
    return interleave(lists)
```

Rewrite first, because every later step needs a standalone question. Decompose next, behind a cheap gate. Then, per sub-question, extract safe filters and search several phrasings. HyDE is left out: on this corpus of figures its regressions are the wrong kind.

For Kvartal the outcome is: follow-ups from recall@5 0.00 to 0.92, comparisons from 0.62 to 0.94, messy queries from 0.50 to 1.00, and on the shared set events from 0.80 to 0.90 and paraphrases from 0.33 to 1.00, with no figure question made worse. The one follow-up still wrong is f08, the rewriter's own error. The price is about three small model calls and three searches per question, before caching.

The paraphrase MRR stays low (0.38) even though recall@5 is 1.00: the right chunk is found but sits around rank 3, behind shorter chunks from the same report. Ordering within the top results is the job of the reranker in chapter 8, and query understanding does not replace it.

### What the scripted models stand for

Offline, each step's model is a `ScriptedModel` in `ch09/steps.py`. It helps to know what was programmed:

- The **rewriter** replays hand-written rewrites for the follow-up and messy sets (stored in the data files as `scripted_rewrite`), including the deliberately wrong one for f08, and otherwise only expands "Q2 2025".
- The **expander** applies a hand-written list of about thirty ordinary synonym patterns. They are general English ("shops" to "stores"), not copied from particular reports, but they were written by someone who had read the corpus, and a real model's rephrasings will overlap your documents less neatly.
- The **HyDE** model replays twenty hand-written hypothetical answers for the event questions, with invented names and figures, and uses templates for the rest. Its gross-margin guess for each company was set to equal a different quarter's real figure. That collision is programmed, to show the mechanism; in a real corpus it happens by chance, most often with round numbers, common names and dates. Its perfect score on event questions reflects hypotheticals written with care, and should not be read as what HyDE achieves in general.
- The **decomposer** replays hand-written sub-questions for the comparison set and otherwise splits at ", and".
- The **filter extractor** and the **router** are keyword rules, with the "summer" and "average" mistakes built in.

Set `AIBOOK_LIVE=1` and the same code calls a real model through `get_model`. The numbers will differ, and the kinds of failure will not.

## Tool walkthrough: Typesense

Typesense is an open-source search engine built around the engine-side features of this chapter: typo tolerance is on by default, synonyms are a first-class resource, and filtering and faceting are part of every query. It stands in for the hand-rolled `normalise` function of exercise 4 and the `where` argument of `Kvartal.search`. The code below was written from the Typesense documentation as checked on 13 December 2026 (the pages link to version 30.2) and **was not executed for this book**, since no search server is installed here. The pages used are listed at each step.

Connect, and create a collection. Fields you want to filter or count by are marked `facet` (https://typesense.org/docs/latest/api/authentication.html, https://typesense.org/docs/latest/api/collections.html):

```python
import typesense

client = typesense.Client({
    "nodes": [{"host": "localhost", "port": "8108", "protocol": "http"}],
    "api_key": "<API_KEY>",
    "connection_timeout_seconds": 2,
})

client.collections.create({
    "name": "kvartal_chunks",
    "fields": [
        {"name": "title", "type": "string"},
        {"name": "section", "type": "string"},
        {"name": "text", "type": "string"},
        {"name": "ticker", "type": "string", "facet": True},
        {"name": "quarter", "type": "string", "facet": True},
        {"name": "year", "type": "int32", "facet": True},
    ],
    "synonym_sets": ["finance-terms"],
})
```

Index the chunks (https://typesense.org/docs/latest/api/documents.html):

```python
documents = [
    {"id": c.id, "title": c.title, "section": c.section, "text": c.text,
     "ticker": c.meta["ticker"], "quarter": c.meta["quarter"], "year": c.meta["year"]}
    for c in chunks
]
client.collections["kvartal_chunks"].documents.import_(documents, {"action": "create"})
```

Synonyms live in synonym sets, which since version 30 are their own resource, linked to a collection by the `synonym_sets` field above or named per search. An item with only `synonyms` is multi-way: each word matches the others. An item with a `root` is one-way: a search for the root also matches the listed words, and not the reverse (https://typesense.org/docs/latest/api/synonyms.html):

```python
client.synonym_sets["finance-terms"].upsert({
    "items": [
        {"id": "sales", "synonyms": ["sales", "revenue", "turnover", "sell", "sold"]},
        {"id": "staff", "synonyms": ["employees", "workforce", "headcount", "staff"]},
        {"id": "q2", "root": "q2", "synonyms": ["second quarter"]},
    ]
})
```

Search, with the extracted filter as `filter_by` (https://typesense.org/docs/latest/api/search.html):

```python
results = client.collections["kvartal_chunks"].documents.search({
    "q": "how much did Kaldera sell",
    "query_by": "title,section,text",
    "filter_by": "ticker:=KALD && quarter:=Q2 && year:=2025",
    "facet_by": "ticker,quarter",
    "num_typos": 2,
})
```

What to know about the parameters, all from the search page:

- `query_by` lists the fields to search; fields earlier in the list weigh more.
- `filter_by` takes conditions joined with `&&`. `:=` is an exact match on the whole value; a plain `:` matches at word level; numbers accept ranges such as `year:[2024..2025]` and comparisons such as `year:>2023`. This is where the output of `safe_where` goes.
- `facet_by` returns counts per value of a field for the current query. Faceting is the interface-side partner of filter extraction: show the user "Kaldera (6), Nordholm (2)" and let them click the filter, instead of having a model guess it.
- `num_typos` (default 2) is the largest number of typos tolerated per word. `min_len_1typo` (default 4) and `min_len_2typo` (default 7) are the shortest words to which one- and two-typo correction applies, so short words are matched exactly.
- `typo_tokens_threshold` (default 1): typo-corrected variants are tried only if a word finds fewer results than this. `drop_tokens_threshold` (default 1): if fewer results than this contain all the query words, words are dropped from the query until enough are found. Set either to 0 to turn the behaviour off. Both are worth knowing about for a corpus of figures: a result that appears because a word was silently dropped, or "corrected", can look like a match for a question it does not answer.
- Synonyms apply to the query text only, not to `filter_by`, and not inside quoted phrase searches. `enable_synonyms` (default true) turns them off for one query.

Tied back to this chapter's code: Typesense replaces the BM25 index, the `where` filter and exercise 4's typo and synonym handling. It does not rewrite follow-ups, split comparisons or extract filters from a sentence; those stay in your code, in front of the engine. Elasticsearch and OpenSearch (chapter 2) provide the same engine-side features with more configuration (fuzzy queries, synonym token filters), and Meilisearch is a comparable alternative with typo tolerance on by default.

## Common mistakes

- **Adding a technique because an article recommended it, without a question set.** Every technique here made something worse. Without a labelled set split by question kind, you will see only the demos that work.
- **Reading only the average.** HyDE raised overall recall and broke five figure questions. List the questions that got worse, every time.
- **Expanding or decomposing before rewriting.** A follow-up with no company in it stays that way through any number of rephrasings.
- **Trusting an extracted filter as a hard filter.** An inferred or out-of-range value turns a ranking problem into an empty result. Validate against the index, keep guesses soft, fall back when nothing comes back.
- **Letting the model build the access filter.** Filters for relevance may come from a model. Filters for permission never do.
- **Running the decomposer on everything.** Most questions are one question. A needless split replaces half the results with noise.
- **Not logging the rewrite.** When an answer is about the wrong company, you need the original message, the rewritten question, the filters and the route in one log line to find out which step did it.
- **Paying a model for what a synonym list does.** The domain's fixed vocabulary belongs in the engine. Measure the model's contribution on top of that.
- **Letting typo tolerance loose on numbers and identifiers.** "2024" is not a misspelling of "2025".

## Summary

The message a user types is raw material for a search query. Rewriting makes it standalone and clean, and is the step a chat product cannot do without. Expansion searches several phrasings and fuses the lists, which closes vocabulary gaps cheaply. HyDE searches with an invented answer; it helps descriptive questions and hurts questions about specific figures, where the invention can match the wrong document. Decomposition splits multi-part questions and gives each part its own search. Filter extraction turns stated constraints into metadata filters, and must be applied defensively because a wrong filter removes the right answer entirely. Routing decides whether report search is the right destination at all. A synonym list and typo tolerance in the engine do part of this with no model. On Kvartal's sets the combined pipeline took follow-ups from recall@5 0.00 to 0.92 and comparisons from 0.62 to 0.94 for about three small model calls per question, and the per-question comparison showed which techniques to leave out.

## Terms introduced

- **query understanding**: the processing between receiving a user's message and running the search, which turns the message into one or more better queries, filters and a destination.
- **query rewriting**: a model call that restates the user's message as a better search query without changing what is asked.
- **standalone question**: a question that can be understood and searched without the conversation it came from.
- **query expansion**: adding synonyms or alternative phrasings to a query so that at least one matches the documents' wording.
- **multi-query retrieval**: running one search per phrasing of a question and merging the result lists.
- **HyDE**: hypothetical document embeddings; searching with a model-written, unsourced answer to the question instead of the question itself.
- **query decomposition**: splitting a multi-part question into standalone sub-questions that are retrieved separately.
- **self-querying (filter extraction)**: a model call that reads constraints such as company and period out of the question and returns them as a metadata filter.
- **query routing**: deciding which index or tool a message is sent to, or that it needs no retrieval.
- **typo tolerance**: a search engine's matching of a query word to indexed words within a small edit distance.
- **synonym list**: a maintained table of words the search engine treats as equivalent.

## Interview questions

**1. A user asks "what about the year before?" in a RAG chat. Walk through what your system does.**
The message is not searchable, so the first step is a rewrite call that gets the recent conversation and returns a standalone question with the company, metric and period filled in. I search with that, show or log the rewritten question next to the original, and pass the rewritten question to the answering model too. I would cap how much history goes into the rewrite, and I would measure the step on a set of real follow-ups, because a wrong rewrite is silent: it produces a fluent question about the wrong thing.

**2. What is HyDE and when would you not use it?**
HyDE asks a model to write a plausible answer with no sources and searches with that text, on the idea that an answer resembles the target passage more than a question does. I would not use it where answers are specific figures, names, dates or identifiers, because the model has to invent one and the invention can match a real value in the wrong document. I would also skip it when questions already use the documents' vocabulary, and where latency is tight, since it generates more text than a rewrite. If I try it, I fuse its results with a search on the original question and check per-question regressions.

**3. How do you merge the results of several queries for one question?**
It depends on what the queries are. For rephrasings of the same question I use reciprocal rank fusion, which works on ranks, needs no score calibration and rewards chunks that several lists agree on. For sub-questions of a comparison I interleave, because the lists answer different questions and each must be represented in the final set. In both cases I retrieve deeper than the final k from each list before merging.

**4. A model extracts `year = 2026` from "who becomes CEO in 2026?" and search returns nothing. What went wrong and how do you prevent it?**
The model treated a word in the question as a constraint on the document's metadata, when the report that answers it is dated 2025. A hard filter turned that mistake into zero candidates. I would validate extracted values against the values the index holds, apply as hard filters only what the question states about the document itself, treat inferred values as boosts, and fall back to an unfiltered search when a filtered one is empty. I would also keep permission filters completely separate from anything a model produces.

**5. When would you use a synonym list instead of model-based expansion?**
For the stable, known vocabulary of the domain: abbreviations, product names, the three words the company uses for revenue. A list is free at query time, predictable, and easy to test. A model is for the open-ended tail and for anything that depends on context. I would put the list in first, then measure what the model adds on top; in this chapter's experiment a list of eight groups beat the model step on the questions it covered and did nothing for the rest.

**6. Your query-understanding layer adds three model calls. How do you keep latency acceptable?**
Use a small fast model, since these are short constrained tasks. Merge steps that read the same input into one structured call (standalone question, filters and route together), and run the rest, and the extra searches, in parallel. Cache rewrites keyed on the instructions and the normalised input. Gate steps so they run only when they can help: no conversational rewrite on a first message, no decomposition for a single-entity question. Then measure latency per stage to see what is left.

**7. How would you evaluate a query-rewriting change before shipping it?**
On a labelled question set split by kind, including follow-ups with their conversations, with recall@k and MRR for retrieval before and after. Beyond the averages I list every question whose rank got worse and read them, because a technique can raise the mean while breaking a whole category. I check the answer-level metric as well, and the added latency and calls per question. In production I log original and rewritten queries so that regressions can be traced.

**8. What is query routing and what happens when it is wrong?**
Routing decides where a message goes: which index, a SQL path for computed answers, or no retrieval for small talk and definitions. A wrong route means the right source is never consulted, so the failure is total for that question, not a matter of rank. I reduce the damage by defaulting to retrieval when unsure, by letting uncertain messages go to more than one route, and by evaluating the router as a classifier with per-route accuracy on labelled messages.

## Exercises

Solutions are in `code/ch09/solutions/`; run each from the `code/` folder, for example `python -m ch09.solutions.ex1_soft_filter`.

1. **Soft filters.** The safe filter throws away inferred values, which costs rank on "at the end of 2025" questions. Write a retriever that keeps stated values as hard filters and uses an inferred quarter as a boost: run a second search with the inferred quarter added, and fuse it with the first using RRF. Compare strict, safe and soft on the shared questions. (Solution: `ex1_soft_filter.py`. Paraphrase MRR returns to 0.52, the strict filter's level, and the "summer" question is found again.)
2. **A guard for HyDE.** Remove from the hypothetical answer every number that does not appear in the question, then search. Measure the three shared kinds against plain HyDE. Which of the two HyDE failures in this chapter does it fix, and which not? (Solution: `ex2_hyde_guard.py`. Figure MRR goes from 0.73 back to 1.00; the "net sales" collision remains.)
3. **Checking sub-questions.** Write a check that rejects a decomposition if any sub-question names no company, and falls back to the original question. Measure on the event and comparison questions. (Solution: `ex3_check_subquestions.py`.)
4. **The engine-side alternative.** Implement one-edit typo correction against the index vocabulary and a synonym list of at most ten groups, with no model call. Compare with the model rewrite and expansion on all three shared kinds and the messy set. Which questions does each approach win? (Solution: `ex4_engine_side.py`; its output is shown in the chapter.)
