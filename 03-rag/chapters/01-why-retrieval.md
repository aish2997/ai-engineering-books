# Chapter 1: Why retrieval

**What you will learn**

- What a language model is, and what a prompt, a token and a context window are, in enough detail to follow the rest of the book.
- The three kinds of thing a model does not know, and why it answers anyway.
- What retrieval-augmented generation (RAG) is, which two halves it has, and how to tell which half caused a wrong answer.
- The whole pipeline at a glance, as a map of the chapters that follow.
- How RAG compares with pasting everything into a long context window and with fine-tuning, and when to use each.
- What RAG does not fix, and how to decide whether a problem needs retrieval at all.

This book is about one job: getting the right text in front of a language model at the moment it answers a question. This chapter explains why that job exists. It uses one small experiment, run three ways, on the company the book returns to most: Kvartal, a fictional product that answers analysts' questions over company earnings reports.

All code is in `code/ch01/`. Run the scripts from the `code/` folder. Everything runs offline against a scripted stand-in for a model, so the output printed here is the output you get. The stand-in is described where it first appears. Every accuracy number it produces illustrates a mechanism; none is a measurement of a real model.

## Models, prompts, tokens and context windows

You need four terms before anything else. If you have read Book 2 of this series you know them; this section is the short version.

A **large language model (LLM)** is a program that takes text in and produces text out, one piece at a time, each piece chosen as a likely continuation of everything before it. It learned what is likely from a very large amount of text during training. You use it through an API: you send a request with text, and you get text back. From your side it is a function from a string to a string, with two properties ordinary functions lack: it is slow (seconds, not milliseconds) and you pay for each call by size.

The **prompt** is the text you send. In practice it has parts: a system prompt with standing instructions ("You answer questions about company reports"), and then one or more messages, the last of which is usually the user's question. The model sees all of it as one sequence.

A **token** is the unit a model reads and writes: a short word, a piece of a longer word, a number fragment or a punctuation mark. As a rule of thumb, English text runs at about four characters per token, so a 2,000-character page is roughly 500 tokens. The exact count depends on the model's tokeniser, and the rule is worse for other languages and for text full of numbers. Tokens matter because both limits and prices are stated in them. The shared code's `estimate_tokens` uses the four-characters rule; a real system asks the provider's token-counting endpoint.

The **context window** is the maximum number of tokens a model can take into account in one request, counting the prompt and the answer together. The current Claude models have a context window of 1 million tokens (https://platform.claude.com/docs/en/build-with-claude/context-windows, checked 13 December 2026); other providers and older models differ. Anything that is not in the context window for a given request does not exist for the model during that request. A model has no memory between requests. Each call starts from its training plus whatever you put in the prompt, and nothing else.

That last sentence is the reason this book exists.

## What a model does not know

A model's knowledge comes from its training text. That leaves three gaps.

**Anything after its training cutoff.** The **training cutoff** is the date after which the model saw no text. A model trained on text up to the middle of one year knows nothing about a report published that autumn. The cutoff is always some months before the model's release, and you will keep using the model for a year or two after that.

**Anything private.** Your company's contracts, tickets, wiki, source code and customer records were never on the public internet, so they were never in the training text. No model knows your refund policy unless you tell it.

**Anything too detailed to have been memorised.** Training does not store documents; it adjusts numbers so that likely continuations become likely. Facts that appear thousands of times in the training text (the capital of France) are reproduced reliably. A figure that appears once, in one PDF, on page 14 (the gross margin of a mid-sized Danish retailer in one quarter) is usually not recoverable, even if the PDF was in the training text.

The third gap is the one that surprises people, because the model seems to know so much. It knows the general shape of things very well and the specific numbers badly.

The serious problem is what happens next. A model asked about something in one of these gaps does not return an error. It produces a likely continuation, and a likely continuation of "What was the gross margin?" is a sentence containing a plausible percentage. This is called **hallucination**: output that is fluent, confident and not supported by anything. The model is doing exactly what it was built to do. Current models are better than older ones at saying "I don't have that information", but you cannot build a product for analysts or lawyers on the hope that the model declines at the right moments.

## Case: Kvartal's first prototype

Kvartal's corpus in this book is 20 interim reports: five fictional Nordic companies, four quarters of 2025 each. A **corpus** is the full set of documents a system is supposed to answer from. Each report is a page of Markdown with sections (Highlights, Segment performance, Costs and margins, Outlook, Questions and answers). The shared code in `code/corpus/kvartal/` also holds 48 test questions with their correct answers and the report section that contains each. The reports are small so that you can read them; real filings are far longer, and the chapter does the arithmetic for real sizes later.

The team's first prototype sends the analyst's question to a model and shows the reply. There is no retrieval and no pasted text.

The offline stand-in for the model is `reader_model()` from the shared `ragkit` package. It has no knowledge of its own. Given sources in the prompt, it picks the one sentence that best matches the question and returns it with the id of the source it came from. Given no usable source, it either says "I don't know" or, when created with `hallucinate=True`, makes up a figure, which stands in for what a real model without sources tends to do. It is a crude reader, and that is useful: when it is handed the wrong text, it gives a confident wrong answer you can see.

`ch01/prototype.py` asks one question three ways. The three ways of filling the prompt are three small functions in `ch01/stages.py`:

```python
def nothing() -> list[Hit]:
    """Stage 1: the question alone."""
    return []


def paste(docs: Sequence[Doc]) -> list[Hit]:
    """Stage 2: whole reports, section by section, in file order."""
    return [Hit(chunk, 0.0) for doc in docs for chunk in chunk_doc(doc)]


def retrieve(index: BM25Index, question: str, k: int = 5) -> list[Hit]:
    """Stage 3: only the k sections that best match the question."""
    return index.search(question, k=k)
```

A `Hit` is a piece of text plus a score; `answer(model, question, hits)` from `ragkit` builds the prompt from those pieces and calls the model. `BM25Index` is a keyword search index, used here as a black box. Chapter 2 builds it from nothing.

```text
$ python -m ch01.prototype
Q: What was Brenna's gross margin, in percent, in the third quarter of 2025?   (the report says 24.2 percent)

1. no context
  sources in prompt:   0   prompt tokens:    74   input cost: $0.00030
  answer: It was approximately 12 percent, in line with the previous year.
2. the five third-quarter reports pasted in
  sources in prompt:  30   prompt tokens: 2,860   input cost: $0.01144
  answer: The gross margin was 24.2 percent. [BREN-2025-Q3#costs-and-margins-1]
3. the one best-matching section
  sources in prompt:   1   prompt tokens:   154   input cost: $0.00062
  answer: The gross margin was 24.2 percent. [BREN-2025-Q3#costs-and-margins-1]

Q: What was Brenna's gross margin, in percent, in the first quarter of 2025?   (the report says 24.1 percent)

2. the five third-quarter reports pasted in
  sources in prompt:  30   prompt tokens: 2,860   input cost: $0.01144
  answer: The gross margin was 24.2 percent. [BREN-2025-Q3#costs-and-margins-1]
3. the one best-matching section
  sources in prompt:   1   prompt tokens:   154   input cost: $0.00062
  answer: The gross margin was 24.1 percent. [BREN-2025-Q1#costs-and-margins-1]
```

The input cost uses the price of `claude-opus-5-5`, $4.00 per million input tokens (https://platform.claude.com/docs/en/about-claude/pricing, checked 13 December 2026). The token counts are estimates.

Three things happened.

**Stage 1: nothing in the prompt.** The answer is a well-formed sentence with a number in it, and the number is invented. Nothing in the reply tells the analyst so. Brenna Retail is fictional, so no model could know the figure, but the result would be the same for a real mid-sized company: the figure is in the third gap.

**Stage 2: five reports pasted in.** The team's next version pastes the five most recent reports, the third-quarter ones, into every prompt. The first answer is now right, and it comes with the id of the section it was read from. This is the central move of the whole field, so it is worth stating plainly: *the model did not need to know the answer; it needed to be able to read it.* Models are far better at reading a fact off the page than at recalling it. Getting the model to answer from supplied text instead of from memory is called **grounding**.

The second question shows what pasting a fixed set costs. The analyst asks about the first quarter. The first-quarter report is not among the five, so the reader returns the closest thing it has, the third-quarter figure, with a citation that looks just as good as the correct one did. The prompt also costs 19 times as much as stage 3 for every question, including the ones that needed one sentence.

**Stage 3: only the relevant section.** The last version searches the corpus for the section that best matches the question and puts only that in the prompt. Both questions are answered correctly, from 154 tokens. The system chose the text per question instead of the team choosing it once for everyone.

## The fix has a name

Finding the text that is relevant to a question is **retrieval**. Putting the retrieved text in the prompt and having the model answer from it is **retrieval-augmented generation (RAG)**: retrieve, then generate.

Stripped of vocabulary, a RAG system is this:

```python
def answer_question(question: str) -> str:
    passages = search(corpus, question)          # retrieval
    prompt = format(passages, question)          # sources first, question last
    return model.complete(prompt)                # generation
```

Nothing about the model changes. The same general-purpose model answers questions about Kvartal's reports, your contracts or last night's logs, because the knowledge arrives in the prompt at question time. Three consequences follow, and they are the reasons RAG became the default way to connect a model to an organisation's information:

- **Fresh.** Add a report to the corpus at 09:00 and the system can answer from it at 09:01. No training is involved.
- **Private.** The documents stay in your storage and are sent to the model only as the few passages a question needs. Access rules can be applied at search time, per user (chapter 14).
- **Checkable.** The answer can name the passage it came from, so a person can verify it. For Kvartal's analysts and for lawyers that is a product requirement (chapter 10).

## Two halves, and which one fails

A RAG system has two halves that fail in different ways.

- The **retrieval** half fails when the passage that contains the answer does not reach the prompt, or reaches it buried under better-ranked wrong ones.
- The **generation** half fails when the right passage is in the prompt and the model still answers wrongly: it reads the wrong line, mixes two sources, or answers when it should have said the sources do not cover the question.

The reason to keep them apart is that you can measure them apart. The test questions record which section holds each answer, so for every question you can check whether that section was among the passages sent to the model. `ch01/compare.py` runs all 48 questions under four conditions and counts answers that give the right figure and cite the right report:

```text
$ python -m ch01.compare
what goes in the prompt              event  figure   para.  unans.  right   tokens  $/1,000 q
  (number of questions)                 20      10      15       3     48
nothing                                  0       0       0       0      0       70      0.28
all 20 reports                          15       0       0       0     15   11,193     44.77
top 5 sections by keyword search        14      10       0       0     24      489      1.96
the section that holds the answer       15      10      15       3     43      161      0.64
```

The columns are the four kinds of question in the set: `event` questions ask about something that happened, in words different from the report's; `figure` questions ask for a number in the report's own words; `paraphrase` questions use different vocabulary ("how much did Brenna sell" where the report says "turnover"); and three are `unanswerable` from this corpus.

Read the last two rows first. With the top five sections from keyword search, 24 of 48 answers are right. With the correct section handed over directly, which is what perfect retrieval would do, the same reader gets 43. The reader did not change between those rows. Nineteen answers were lost before the model saw a word.

`ch01/which_half.py` classifies the 24 wrong answers of the keyword-search row:

```text
$ python -m ch01.which_half
 24  correct
 14  retrieval: the right section was not in the prompt
  7  generation: the right section was in the prompt
  3  answered a question the corpus cannot answer

retrieval: the right section was not in the prompt
  Q: Which company did Nordholm buy in early 2025, and what did it pay?
  A: For the next quarter the company expects net sales of between SEK 2,161 million and SEK 2,247 million. [NORD-2025-Q1#outlook-1]

generation: the right section was in the prompt
  Q: What payout to shareholders did Nordholm's board suggest for the year?
  A: Founder Jonas Bergström told the board he will step down as chief executive at the end of the year; Chief Product Officer Amira Hassan will succeed him on 1 January 2026. [VNTR-2025-Q3#highlights-1]

answered a question the corpus cannot answer
  Q: What was Nordholm's gross margin in the first quarter of 2024?
  A: The gross margin was 38.5 percent. [NORD-2025-Q1#costs-and-margins-1]
```

Fourteen of the 24 failures are retrieval failures: the question said "buy" and the report said "acquisition", so the right section never arrived, and the reader did what readers do with the wrong page. The third example is a different trap. The corpus has no 2024 reports, the search returned the nearest thing (2025), and the reader answered from it.

These counts come from a scripted reader and a deliberately plain search, so do not quote them. The pattern is what carries over to real systems, where the reader is much stronger than this one: when the right passage is in the prompt, a good model usually answers correctly, and when it is not, no model can. That is why this book spends ten chapters on retrieval and one on the prompt. It is also the first habit to form: **when an answer is wrong, look at what was retrieved before you touch the prompt.**

The "all 20 reports" row needs a caution. The scripted reader, given 120 sections, often finds two sentences that match the question equally well and takes the first, which is why it gets no `figure` question right there. A real model reading 11,000 tokens would do far better than that. The row is in the table for its token count, which the next section builds on, and as a caricature of a real effect described below.

## The pipeline at a glance

A production RAG system has two paths. One runs when documents arrive; the other runs when a question arrives.

**Ingestion** is everything done to a document before any question is asked:

1. **Parse.** Turn the file (PDF, HTML, Word, a scan) into clean text with its structure: headings, tables, page numbers. What the parser loses, nothing later can find. Chapter 5.
2. **Chunk.** Split the text into passages small enough to retrieve precisely and to fit several into a prompt. The 120 "sections" above are chunks. Chapter 6.
3. **Index.** Build the data structure that makes search fast. An **index** is to a corpus what the index at the back of a book is to its pages: you look up a word and get the places to read, instead of reading everything. There are two main kinds: keyword indexes (chapter 2) and vector indexes, which search by meaning (chapters 3 and 4).

The **query** path runs per question:

1. **Retrieve.** Search the index for the passages most likely to contain the answer. Often this is several steps: rewrite the question into a better search query (chapter 9), run keyword and vector search together and merge the results, then reorder the best candidates with a slower, more accurate model (chapter 8).
2. **Build the prompt.** Put the chosen passages, labelled with ids, in front of the question, with instructions to answer only from them. Chapter 7.
3. **Generate.** Call the model.
4. **Cite.** Return the answer with the passages it rests on, and check that the citations are real. Chapter 10.

Chapter 7 assembles the first complete pipeline. After chapter 10, the book covers what a single search-then-answer pass cannot do: questions that need several searches (chapter 11), questions about relationships between entities (chapter 12), questions whose answer is a computation over rows (chapter 13), and serving many customers from one index without leaking one customer's documents to another (chapter 14). Chapter 15 builds one system with all of it.

Evaluation runs through every chapter. Each change is measured on the same 48 questions, by kind, at two points: did retrieval find the right section, and was the final answer right.

## RAG versus a long context window

Context windows are now large. If a model can read a million tokens, the obvious question is why you would retrieve at all instead of pasting the corpus into every prompt. Stage 2 of the prototype was a small version of that idea. Four things decide it.

**Corpus size.** Kvartal's toy reports are about 420 tokens each. Assume a real quarterly filing is about 30,000 tokens (the book's illustration; real ones vary widely). `ch01/scale.py` does the arithmetic for a 1-million-token window at $4.00 per million input tokens and 2,000 questions a day:

```text
$ python -m ch01.scale
 filings  corpus tokens  fits in window $ per question  $ per day
       1         30,000  yes                     0.120        240
       5        150,000  yes                     0.600      1,200
      20        600,000  yes                     2.400      4,800
      33        990,000  yes                     3.960      7,920
     100      3,000,000  no                          -          -
   5,000    150,000,000  no                          -          -

retrieval, any corpus size: 2,000 tokens of context, $0.008 per question, $16 per day
```

Thirty-three filings fill the window. Kvartal's real target is thousands of filings, which is not close to fitting in any model's window. Most organisational corpora are in the same position.

**Cost.** Even when the corpus fits, you pay for every token on every question. Twenty filings cost $2.40 per question against less than one cent with retrieval. Prompt caching, where the provider charges much less for a prompt prefix it has processed recently, narrows this gap a great deal when many questions share the same pasted documents (Book 2 covers it). It does not help when each question needs a different set of documents.

**Latency.** A model must process the whole prompt before it writes the first word of the answer, and the time grows with prompt length. A search over an index takes milliseconds to tens of milliseconds; reading several hundred thousand tokens takes much longer than reading two thousand. For an interactive product, that difference is the user's wait.

**Attention.** A model does not read a long prompt as carefully as a short one. Anthropic's documentation says it directly: "more context isn't automatically better. As token count grows, accuracy and recall degrade, a phenomenon known as *context rot*" (the context-windows page cited above). A fact in the middle of several hundred thousand tokens of similar-looking text, such as one quarter's margin among nineteen other quarters' margins, is more likely to be missed or confused with a neighbour than the same fact in a five-passage prompt. The scripted reader's collapse in the "all 20 reports" row exaggerates this effect enormously, but the direction is real. How large the effect is depends on the model and the task, so measure it on your own questions.

None of this makes a long context window useless. It changes what the window is for:

- **Small, stable knowledge: skip retrieval.** If everything the model needs is a 3-page policy, put it in the system prompt, cache it, and stop. Retrieval would add a component that can fail and nothing else.
- **Retrieve generously.** A large window lets you pass twenty passages, or whole sections, or the full document a good passage came from, instead of five clipped fragments. Retrieval narrows millions of tokens to tens of thousands; the model's reading does the rest. Chapters 6 and 11 use this.
- **Whole-document tasks.** "Summarise this filing" or "compare these two contracts clause by clause" need the entire text. Put it in the window. Retrieval's job there is at most to find which documents to load.

So the practical answer is both. Retrieval decides what goes into the window, and the window's size decides how generous retrieval can be.

## RAG versus fine-tuning

**Fine-tuning** means training an existing model further on your own examples so that its behaviour changes. It is the other thing people reach for when a model "doesn't know our stuff", and it is usually the wrong tool for that complaint.

The useful distinction is knowledge versus behaviour.

- **Knowledge** is facts: what the margin was, what clause 14 says, who approved the refund. Facts change, must be traceable to a source, and often may be seen by some users and not others. RAG handles all three: update the index, cite the passage, filter by permission.
- **Behaviour** is how the model responds: the format, the tone, the classification scheme, the domain's style of reasoning. Behaviour is stable, and you can show it with examples. Fine-tuning changes it. So, much more cheaply, does a clear prompt with a few examples, which you should try first.

Fine-tuning is a poor way to add knowledge for the same reason training was: it adjusts the model toward likely continuations and does not store documents. A model fine-tuned on Kvartal's reports would write more like a report. It would still not reliably produce the one correct figure, could not say where a figure came from, and would need retraining when the next quarter arrived. The two also combine: a team may fine-tune a model to write answers in its house style, or train a better embedding model for its domain (chapter 3), and still retrieve every fact.

## What RAG does not fix

RAG moves the source of truth from the model's memory to your documents. That creates limits of its own.

**A wrong source.** The model answers from what it is given. If the corpus contains a superseded contract, a draft with the wrong figure, or two documents that disagree, the answer inherits the problem and cites it with confidence. The quality of a RAG system is bounded by the quality and currency of its corpus; much of the work in chapters 5 and 14 is keeping the corpus clean and current.

**A question that needs the whole corpus.** "Which company's margins improved most in 2025?" has no passage that states the answer. It is spread over 20 reports. Retrieving the five best-matching passages returns five fragments and a partial, misleading answer. Questions that aggregate, count, rank or compare across many documents need a different mechanism: several searches planned by the model (chapter 11), a graph (chapter 12) or a database query (chapter 13).

**Reasoning errors.** With the right passages in the prompt, a model can still subtract wrongly, misread a table, or confuse millions with thousands. Retrieval makes the answer possible, and the model can still get it wrong.

**Unanswerable questions.** When the corpus does not contain the answer, search still returns its top results, because it ranks whatever it has. The Nordholm 2024 example above is the result. A system has to be built to say "the sources do not cover this" (chapters 7 and 10).

**Hallucination, entirely.** Grounding reduces invented answers a great deal. It does not make them impossible. A model can still add a detail that is not in the sources, which is why chapter 10 verifies citations in code instead of trusting them.

## Does this problem need retrieval?

Retrieval is a system to build, measure and operate. Before adding it, ask five questions.

1. **Does the answer depend on text the model was not trained on?** If the task is translation, rewriting, summarising what the user just pasted, or general programming help, the model already has what it needs. Retrieval adds nothing.
2. **Is the needed text small and stable?** A few pages that rarely change belong in the prompt. As a rough guide, if all of it fits in a few thousand tokens and every question needs the same text, do not retrieve.
3. **Is the complaint about facts or about behaviour?** "It gets our numbers wrong" is a knowledge problem. "It writes in the wrong tone" or "it uses the wrong format" is a prompt problem first and a fine-tuning problem second.
4. **Is the answer written down somewhere, or computed?** If a sentence or a table cell in some document states the answer, text retrieval can find it. If the answer is a total, an average or a ranking over many records, you need a query over structured data.
5. **Do you need to show where the answer came from, or restrict who can see what?** If yes, you need retrieval over sources you control, whatever the corpus size.

Kvartal answers these as: yes; no (thousands of long filings, new ones every week); facts; mostly written down, sometimes computed; and yes to both. So it needs retrieval, with a database path for the computed questions. Helpline, the support assistant from the series' other books, has a one-page shop policy: a 30-day return window, a 15% restocking fee on opened items, refunds within 5 business days. That text belongs in the system prompt. Helpline needs retrieval only if it grows a help centre of hundreds of articles.

## Tool walkthrough: OpenAI file search

Several model providers offer retrieval as a hosted tool: you upload files, and the provider parses, chunks, embeds, indexes and searches them and feeds the results to the model. OpenAI's file search is one. It is worth seeing early because it is the whole pipeline of this book behind two API calls, and looking at what you cannot see is a good way to learn what the pipeline contains.

The code below is written from OpenAI's documentation (https://developers.openai.com/api/docs/guides/tools-file-search and https://developers.openai.com/api/docs/guides/retrieval, both checked 13 December 2026). It was not executed for this book, because it needs an account and uploads files to a third party. The model name is the one in the documentation's examples on that date.

Ingestion is a **vector store**, OpenAI's name for a hosted index, and one upload per file:

```python
from pathlib import Path

from openai import OpenAI

client = OpenAI()  # reads the API key from the environment

vector_store = client.vector_stores.create(name="kvartal-reports")

for path in sorted(Path("corpus/kvartal").glob("*.md")):
    with open(path, "rb") as f:
        client.vector_stores.files.upload_and_poll(vector_store_id=vector_store.id, file=f)
```

`upload_and_poll` returns when the file has been parsed, chunked and embedded. The query path is one call with the tool attached:

```python
response = client.responses.create(
    model="gpt-6.3-astra",
    input="What was Brenna's gross margin in the third quarter of 2025?",
    tools=[{
        "type": "file_search",
        "vector_store_ids": [vector_store.id],
        "max_num_results": 5,
    }],
    include=["file_search_call.results"],
)
print(response.output_text)
```

The model decides whether to search, writes the search queries itself, receives the matching chunks and answers. The response's `output` list holds a `file_search_call` item with the `queries` that were run, and a message whose text carries `file_citation` annotations naming the file each claim came from. The retrieved chunks themselves are returned only because of the `include` line; by default they are not.

Mapped to this chapter's pipeline:

| Step | In your own code | With file search |
|---|---|---|
| Parse | you choose a parser | done for you; a fixed list of file types |
| Chunk | you choose the strategy | 800-token chunks with 400 tokens of overlap by default; the sizes are adjustable (`chunking_strategy`) |
| Index and search | your keyword and vector indexes | embedding search by default, with an option to blend in keyword matches; a ranker and a score threshold you can set |
| Query rewriting | your code | the model writes the queries |
| Prompt | your template | hidden |
| Citations | your format and checks | file-level annotations |

What you gain is time: a working system in an afternoon, with nothing to host. What you give up:

- **Visibility.** You cannot see the parsed text, so you cannot tell whether a table survived. You see the chunks that were retrieved only if you ask, and you never see the prompt the model received. When an answer is wrong, the "which half failed" check from this chapter is harder to run.
- **Control.** One chunking scheme with two numbers to adjust, the provider's embedding model, the provider's ranker. If keyword search would have found the exact figure and embedding search did not, your options are limited to what the API exposes.
- **Portability.** The index lives with one provider and works with that provider's models. Changing model vendor means rebuilding ingestion.
- **Data location and cost.** Your documents are stored on the provider's systems. On the pricing page (https://developers.openai.com/api/docs/pricing, checked 13 December 2026) storage is free for the first gigabyte and $0.10 per gigabyte per day after that, and each file search call in the Responses API costs $2.50 per thousand, on top of the tokens of the retrieved chunks.

A reasonable use is as a baseline. Upload a sample of your corpus, run your test questions, and you have a number to beat and a list of the questions it gets wrong. Teams that need per-user permissions, their own parsing of difficult documents, or an explanation for every retrieval failure usually end up owning the pipeline. Other providers have comparable hosted retrieval (Google's Gemini API has a file search tool, and Amazon Bedrock has Knowledge Bases); the trade-offs have the same shape.

## Common mistakes

- **Tuning the prompt when retrieval is the problem.** If the right passage never reached the model, no wording of the instructions will produce the answer. Check what was retrieved first.
- **Treating a larger context window as a replacement for retrieval.** The window does not hold a real corpus, every token is paid for on every question, and precision drops as the prompt grows. Use the window to be generous with what you retrieve.
- **Fine-tuning to add facts.** It changes behaviour. The facts will be stale at the next update and cannot be cited.
- **Adding retrieval to a problem that fits in the prompt.** A three-page policy needs a system prompt, not an index.
- **Measuring only the final answer.** Without a separate check on retrieval you cannot tell which half to fix, and you will fix the wrong one.
- **Assuming the corpus is right.** Outdated and duplicated documents produce confident, cited, wrong answers.
- **No path for "not in the sources".** Search always returns something. Unless the system can decline, it will answer questions the corpus cannot answer.
- **Testing on three questions you wrote while building.** They are the three questions the system was shaped around. Use a set that covers the kinds of question real users ask, including paraphrases and unanswerable ones.

## Summary

A language model knows what was common in its training text. It does not know what is recent, private or too specific to have been memorised, and when asked about those things it produces a plausible answer anyway. Models read far better than they recall, so the fix is to find the relevant text and put it in the prompt: retrieval, then generation. A RAG system has an ingestion path (parse, chunk, index) and a query path (retrieve, build the prompt, generate, cite). Its two halves fail differently and can be measured separately; in this chapter's run, most wrong answers were lost at retrieval, before the model read anything. A long context window complements retrieval and does not replace it: corpus size, cost, latency and attention all favour sending the model a small, relevant prompt. Fine-tuning changes how a model behaves and is a poor way to give it facts. RAG does not repair a wrong corpus, a question that needs every document, or a reasoning error, and it needs a deliberate way to say that the sources do not contain the answer.

## Terms introduced

- **LLM**: a large language model, a program that produces text one token at a time as a likely continuation of the text it is given.
- **prompt**: the text sent to a model in one request, usually a system prompt with instructions followed by one or more messages.
- **token**: the unit of text a model reads and writes, roughly four characters of English, in which limits and prices are stated.
- **context window**: the maximum number of tokens, prompt and answer together, that a model can take into account in one request.
- **training cutoff**: the date after which a model saw no text during training.
- **hallucination**: fluent, confident model output that is not supported by the model's sources or by fact.
- **retrieval**: finding, in a collection of documents, the passages relevant to a question.
- **RAG**: retrieval-augmented generation, in which a system retrieves relevant passages and puts them in the prompt so that the model answers from them.
- **corpus**: the full set of documents a retrieval system is meant to answer from.
- **ingestion**: the work done on documents before any question is asked: parsing, chunking and indexing.
- **index**: a data structure built from a corpus so that search does not have to read every document.
- **grounding**: having a model answer from text supplied in the prompt instead of from what it remembers from training.
- **fine-tuning**: training an existing model further on your own examples, which changes how it behaves and is not a reliable way to add facts.

## Interview questions

**1. What is RAG, and what problem does it solve?**
Retrieval-augmented generation: at question time the system searches a corpus for relevant passages, puts them in the prompt, and the model answers from them. It solves the problem that a model does not know recent, private or highly specific information and will invent an answer when asked. Because knowledge arrives in the prompt, it can be updated without training, restricted per user and cited.

**2. A RAG system gives a wrong answer. How do you debug it?**
First look at what was retrieved for that question. If the passage containing the answer was not in the prompt, it is a retrieval failure, and I would look at the query, the chunking and the index. If the passage was there and the answer is still wrong, it is a generation failure, and I would look at the prompt, the number and order of passages and the model. If the corpus has no answer, the fault is the missing path for declining. Then I would check whether the failure is one question or a class, using a labelled question set.

**3. Context windows are a million tokens now. Why not put all the documents in the prompt?**
Most real corpora do not fit: at 30,000 tokens a filing, 33 filings fill a million-token window. When they do fit, every token is billed on every question and adds latency before the first word. Accuracy also degrades as the prompt grows, which providers document. The window is still valuable: it lets retrieval pass whole sections or documents instead of small fragments, and for a small stable corpus I would skip retrieval and paste the text, with prompt caching.

**4. When would you fine-tune instead of using RAG?**
When the gap is behaviour and not knowledge: a consistent output format, a tone, a classification scheme, or a narrow skill that prompting with examples has not achieved. For facts I would use retrieval, because facts change, need citations and may need access control, and fine-tuning gives none of those. The two can be combined, for example a fine-tuned embedding model inside a RAG system.

**5. What can RAG not fix?**
A corpus that is wrong, outdated or contradictory; questions whose answer is an aggregate over many documents and is stated in none of them; arithmetic and reading errors made with the right passage in view; and questions the corpus cannot answer, unless the system is built to say so. It reduces hallucination without eliminating it.

**6. Walk me through the stages of a RAG pipeline.**
Ingestion: parse documents to clean structured text, split them into chunks, and index the chunks, typically with both a keyword index and embeddings in a vector index. Query time: optionally rewrite the question, retrieve candidates, often merge keyword and vector results and rerank them, build a prompt with the labelled passages and the question, generate, and return the answer with citations that are verified. Around all of it: a labelled question set that measures retrieval and answer quality separately.

**7. How would you decide whether a new feature needs retrieval at all?**
I would ask whether the answer depends on text the model has not seen, how large that text is and how often it changes, whether the answer is stated in a document or computed from records, and whether sources must be shown or access restricted. A few stable pages go in the prompt. Computed answers go to a database query. Large, changing, citable text needs retrieval.

**8. What are the trade-offs of a provider-hosted retrieval tool compared with building the pipeline?**
The hosted tool gives a working system quickly with nothing to operate. In exchange I lose sight of the parsed text and the final prompt, have little control over chunking, embedding model and ranking, tie the index to one model provider, and store the documents with that provider. I would use it for a baseline or a small internal tool, and own the pipeline when I need permissions, difficult document parsing, or the ability to explain every failure.

## Exercises

Solutions are in `code/ch01/solutions/`. Run them from the `code/` folder, for example `python -m ch01.solutions.ex1_top_k`.

1. **How many sections to retrieve.** `compare.py` retrieves the top 5 sections. Run the 48 questions with the top 1, 3, 5, 10 and 20. For each, report how many of the 45 answerable questions had the right section in the prompt, how many of the 48 answers were right, the mean prompt tokens and the cost per 1,000 questions. Explain why the two counts do not rise together. (`ex1_top_k.py`)
2. **The budget, not the window.** Write `max_pasteable_tokens(window, budget_per_question)`, which returns how many tokens of corpus you can paste into every prompt given a context window and a spending limit per question at $4.00 per million input tokens. Tabulate it for windows of 200,000 and 1,000,000 tokens and budgets of $0.01, $0.05, $0.50 and $5.00, and say which limit binds in each row. (`ex2_budget.py`)
3. **Triage.** For each of these eight problems, decide between retrieval, pasting the text into the prompt, a database query, or no added knowledge at all, and encode your reasoning as a function: answering questions over 5,000 filings; answering questions about a 2-page returns policy; rewriting support replies in the company's tone; "which company had the highest average margin in 2025?"; translating product descriptions; answering questions about yesterday's order status; explaining a clause with reference to a firm's 40,000 contracts; summarising a transcript the user pasted. (`ex3_triage.py`)
