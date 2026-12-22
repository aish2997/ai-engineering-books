# Chapter 9: Evaluating retrieval and RAG

## What you will learn

- What retrieval-augmented generation is, what its parts are, and why each part needs its own eval.
- How to build a labelled retrieval set and compute recall@k, precision@k, MRR and nDCG by hand and in code.
- How to judge a generated answer for groundedness, relevance, completeness, correct refusal and citation accuracy, one claim at a time.
- How to attribute a wrong end-to-end answer to the retrieval stage or the generation stage.
- How to handle the cases that break simple RAG evals: multi-hop questions, tables, stale documents, unanswerable questions and permission filters.
- How the Ragas library maps onto the metrics you wrote yourself.

## What RAG is and why it exists

An LLM (the language model behind your product) knows only what was in its training data. It has never seen your company's contracts, last week's earnings call or a customer's order history. Ask it about them and it will either say it does not know or, worse, produce a fluent answer that is made up. A made-up statement presented as fact is called a **hallucination**.

The fix most products use is simple to state: before asking the model, look up the documents that probably contain the answer and paste them into the prompt. The model then answers by reading, which it is good at, instead of recalling, which it cannot do for data it never saw. This pattern is **retrieval-augmented generation**, or **RAG**. **Retrieval** is the lookup step: given a question, find the pieces of your documents most likely to help.

Pasting every document into every prompt does not work. The documents usually do not fit, you pay per token (the unit of text a model reads, Chapter 2), and models answer less reliably when the one relevant paragraph is buried in a hundred irrelevant pages.

## The parts of a RAG system

A RAG system has an offline part that prepares documents and an online part that answers questions.

**Chunking.** Documents are split into **chunks**: passages small enough to retrieve and quote individually, typically a few sentences to a page. How you split matters more than it looks. Split in the wrong place and a table ends up in one chunk while the heading that says what the table is about ends up in another. That exact failure drives this chapter's case.

**Embeddings.** To search by meaning and not only by matching words, each chunk is turned into an **embedding**: a list of numbers (often around a thousand) produced by a model, arranged so that texts with similar meaning get similar lists. "How many people work here" and "headcount stood at 6,150" share no important words, but their embeddings are close.

**Search.** When a question arrives, it is embedded the same way, and the index returns the chunks whose embeddings are closest. You ask for a fixed number, called **top-k**: with k = 5 you get the five best-scoring chunks, in ranked order. Many systems also run a classic keyword search and merge the two result lists, which is called hybrid search, and some add a reranker, a second and slower model that reorders the candidates.

**Generation.** The retrieved chunks are pasted into the prompt along with the question and an instruction such as "answer using only the context below and cite the chunk you used". The pasted chunks are the **context**. The model writes the answer.

In code, the online part is two function calls:

```python
def answer(self, question: str) -> RagOutput:
    retrieved = self.retriever.search(question, self.k)
    prompt = build_prompt(question, [self.chunks[i] for i in retrieved])
    return RagOutput(self.model.complete(prompt, system=SYSTEM).text, retrieved)
```

Note that the output carries the retrieved chunk ids along with the answer. Without them you cannot evaluate the stages separately, and that separation is the central idea of this chapter.

## Two stages, two kinds of failure

A RAG system can give a wrong answer in two quite different ways.

1. **Retrieval fails.** The chunk containing the answer is not in the context. The model then has nothing correct to read. It may refuse, answer a nearby question, or hallucinate.
2. **Generation fails.** The right chunk is in the context, and the model still gets it wrong: it misreads a number, adds a claim the context does not support, miscalculates, picks the outdated one of two conflicting passages, or cites the wrong source.

These need different fixes: retrieval failures are fixed in chunking, indexing and search, and generation failures in the prompt, the model choice or post-processing. End-to-end accuracy alone cannot tell you which you have.

So a RAG eval has three layers:

| Layer | Question it answers | Needs a model call? |
|---|---|---|
| Retrieval eval | Did the search return the chunks that contain the answer? | No |
| Generation eval | Given the context it got, did the model answer faithfully and cite correctly? | Yes, a judge |
| End-to-end eval | Was the final answer right? | Sometimes |

Retrieval evals are cheap and deterministic because no model runs. Run them first.

## Case: Kvartal's 74%

Kvartal answers analysts' questions over earnings-call transcripts and financial filings. The team has an eval set of 300 questions with reference answers written by two former equity analysts. End-to-end accuracy is 74%: 222 right, 78 wrong. For two weeks the team has changed the prompt, and accuracy has moved between 73% and 75%.

The numbers in this case are the book's own example. The code in this chapter runs the same analysis on a smaller sample you can read in full: 36 chunks from three fictional companies' calls and 33 questions. Its numbers differ from Kvartal's 300-question numbers, and the shape of the finding is the same. We will return to Kvartal's figures after building the tools.

## Building a labelled retrieval set

To evaluate retrieval you need, for each question, the ids of the chunks that should be found. That is the whole dataset: question in, relevant chunk ids out.

Here is one row from `code/ch09/data/questions.jsonl`:

```json
{"id": "q11", "input": "What was Nordwind's cloud revenue in the third quarter of fiscal 2025?",
 "expected": {"relevant": {"nw-02": 2, "nw-01": 1}, "facts": ["$412 million"]},
 "tags": ["table"]}
```

The labels are graded. Grade 2 means the chunk contains the answer; grade 1 means it is related and helpful but not sufficient. Here `nw-02` is the segment revenue table and `nw-01` is the CEO's remark that total revenue grew because of cloud. Binary metrics (recall, precision, MRR) use only the grade-2 chunks. nDCG uses the grades. The `facts` are strings a correct answer must contain, used later for the end-to-end check, and the tags are slices (subsets of the eval set you report separately, as in Chapter 3).

Practical rules for building this set:

- **Label chunk ids, and keep them stable.** If you re-chunk the corpus, the ids change and your labels are void. Either label at the document-and-span level (document id plus character offsets) and map spans to whatever chunks exist, or accept relabelling when you change chunking.
- **Write questions the way users ask them.** A user asks "how many people work at Nordwind"; the transcript says "headcount". Questions that reuse the document's wording make retrieval look better than it is.
- **Tag by what makes retrieval hard.** The sample uses `prose`, `table`, `synonym` (the question uses different words from the chunk), `multi_hop` (the answer needs two chunks) and `no_answer` (nothing in the corpus answers it).
- **Include questions with no answer.** They have an empty relevant set and cannot be scored with recall, and they are essential for testing refusal end to end.
- **Expect incomplete labels.** An annotator labels the chunks they found. A retriever may return a relevant chunk nobody labelled, and it is counted as wrong. When a new retriever scores oddly low, read its top results and add missing labels.

Fifty to a few hundred labelled questions is a normal size. The sample has 30 answerable questions and 3 unanswerable ones.

## Retrieval metrics, worked by hand

Take one question, q11, and suppose the retriever returned these five chunks, best first:

```
position:   1       2       3       4       5
chunk:      nw-01   nw-05   nw-02   nw-12   nw-07
grade:      1       0       2       0       0
```

The answer chunk `nw-02` is at position 3. The related chunk `nw-01` is at position 1.

**Recall@k** asks: of the chunks that should be found, what fraction is in the top k? There is one answer chunk. In the top 1 it is absent, so recall@1 = 0/1 = 0. In the top 3 it is present, so recall@3 = 1/1 = 1.0, and recall@5 = 1.0. For a question needing two chunks with one found, recall would be 0.5. Recall matters most for RAG, because a chunk that is not retrieved cannot be used.

**Precision@k** asks: of the top k slots, what fraction holds a relevant chunk? Precision@3 = 1/3 = 0.33 and precision@5 = 1/5 = 0.20. Notice the ceiling: with one answer chunk, precision@5 can never exceed 0.20. Precision is useful for spotting noisy context and is a poor absolute target.

(Recall and precision here are the same ideas as in Chapter 5, applied to a ranked list cut off at k.)

**MRR**, mean reciprocal rank, asks how high the first relevant chunk sits. For one question the reciprocal rank is 1 divided by the position of the first relevant chunk: here 1/3 = 0.333. If it were first, 1.0; if nothing relevant was returned, 0. MRR is the mean over all questions. Three questions with reciprocal ranks 1, 1/3 and 0 give an MRR of 0.44. MRR looks only at the first hit, so it suits questions with a single answer chunk.

**nDCG**, normalised discounted cumulative gain, handles graded labels and several relevant chunks. Each position earns its chunk's grade divided by a discount that grows with position, log2(position + 1):

```
position 1: grade 1 / log2(2) = 1 / 1.000 = 1.000
position 2: grade 0                       = 0
position 3: grade 2 / log2(4) = 2 / 2.000 = 1.000
DCG@5 = 2.000
```

The best possible ordering puts grade 2 first and grade 1 second: 2/1.000 + 1/log2(3) = 2 + 0.631 = 2.631. nDCG is the ratio, 2.000 / 2.631 = 0.760. A perfect ranking scores 1.0. nDCG rewards putting the best chunk first.

The implementations are a few lines each (`code/ch09/metrics.py`):

```python
def recall_at_k(ranked: list[str], relevant: set[str], k: int) -> float:
    if not relevant:
        raise ValueError("recall is undefined when nothing is relevant")
    return len(set(ranked[:k]) & relevant) / len(relevant)

def precision_at_k(ranked: list[str], relevant: set[str], k: int) -> float:
    return len(set(ranked[:k]) & relevant) / k

def reciprocal_rank(ranked: list[str], relevant: set[str]) -> float:
    for position, chunk_id in enumerate(ranked, start=1):
        if chunk_id in relevant:
            return 1.0 / position
    return 0.0

def dcg_at_k(gains: list[float], k: int) -> float:
    return sum(g / math.log2(pos + 1) for pos, g in enumerate(gains[:k], start=1))

def ndcg_at_k(ranked: list[str], grades: dict[str, int], k: int) -> float:
    actual = dcg_at_k([grades.get(c, 0) for c in ranked], k)
    ideal = dcg_at_k(sorted(grades.values(), reverse=True), k)
    return actual / ideal if ideal else 0.0
```

Running `python3 -m ch09.worked_metrics` reproduces the hand calculation:

```
ranked: ['nw-01', 'nw-05', 'nw-02', 'nw-12', 'nw-07']
grades: {'nw-02': 2, 'nw-01': 1}
k=1  recall@1 = 0.00   precision@1 = 0.00
k=3  recall@3 = 1.00   precision@3 = 0.33
k=5  recall@5 = 1.00   precision@5 = 0.20
reciprocal rank = 0.333
gains by position: [1, 0, 2, 0, 0]
DCG@5   = 2.000
ideal   = 2.631
nDCG@5  = 0.760
```

## Running the retrieval eval

The sample corpus has two kinds of chunk. Prose chunks are sentences from the call. Table chunks look like this, exactly as a naive chunker would leave them after cutting the table away from its heading:

```
Segment | Q3 FY25 | Q3 FY24 | Change
Cloud | 412 | 365 | +13%
Licences | 138 | 151 | -9%
Services | 74 | 70 | +6%
Total rev | 624 | 586 | +6%
```

The chunk does not say "Nordwind". It does not say "revenue" (it says "rev") or "third quarter" (it says "Q3").

The baseline `KeywordRetriever` ranks chunks by how many distinct query words they contain. It is deliberately weak in three ways: it only sees whole alphabetic words, so `Q3` and `412` vanish; it treats every word as equally informative; and it searches chunk text alone. This book's code runs offline, so there is no embedding model here. A real embedding search handles synonyms far better than this baseline and is still commonly weak on tables and exact figures.

The eval uses `evalkit` from Chapter 3. The task function is the retriever's `search`, the output is a ranked list of ids, and each metric is a scorer:

```python
def recall_at_5(case: Case, ranked: list[str]) -> Score:
    value = recall_at_k(ranked, answer_chunks(case), K)
    missing = sorted(answer_chunks(case) - set(ranked[:K]))
    return Score("recall@5", value, f"missing {missing}" if missing else "")
```

`python3 -m ch09.eval_retrieval` compares three retrievers (the output below is trimmed to the first three misses):

```
36 chunks, 30 questions with labelled chunks

retriever              recall@1     recall@5  precision@5          mrr       ndcg@5
keyword                    0.28         0.60         0.13         0.43         0.52
keyword+headings           0.45         0.88         0.19         0.63         0.74
improved                   0.68         0.98         0.21         0.82         0.89

recall@5 by slice         prose        table      synonym    multi_hop
keyword                    1.00         0.42         0.20         0.50
keyword+headings           1.00         0.92         0.60         0.75
improved                   1.00         1.00         1.00         0.75

Baseline misses at k=5:
  q11 [table] What was Nordwind's cloud revenue in the third quarter of fiscal 2025?
      got ['nw-01', 'nw-06', 'bl-01', 'nw-04', 'nw-05']  missing ['nw-02']
  q12 [table] What was Halden's snacks revenue in the third quarter?
      got ['hf-01', 'nw-01', 'bl-01', 'nw-04', 'nw-05']  missing ['hf-02']
  q13 [table] What was Brightline's operating income in the third quarter?
      got ['bl-01', 'nw-01', 'nw-04', 'hf-01', 'nw-03']  missing ['bl-03']
  ...
```

The overall recall@5 of 0.60 hides the real story, which the slices show: prose questions are perfect, table questions sit at 0.42 and synonym questions at 0.20. Always report retrieval metrics by slice.

The second row changes one thing: each chunk is indexed together with its document title and section heading ("Nordwind Systems Q3 FY2025 earnings call, Revenue by segment, USD millions"). That is a chunking change, and it lifts table recall from 0.42 to 0.92 with no change to the search algorithm. The third row adds query expansion from a small synonym table (standing in for embeddings) and BM25 ranking, a standard keyword-scoring formula that gives rare words more weight than common ones.

## What "good" depends on

There is no universal target for these metrics.

- **What the generator needs.** For a factual question with one answer chunk, recall@k is close to a hard ceiling on end-to-end accuracy: if recall@5 is 0.62 on a slice, accuracy on that slice will not be much above 62%, whatever the prompt says.
- **The choice of k.** A larger k raises recall and lowers precision. More context costs tokens and adds distractors. Plot recall at k = 1, 3, 5, 10, 20 and pick the smallest k where the curve flattens.
- **Corpus size.** In a 36-chunk corpus, k = 5 returns 14% of everything, so recall is flattering. Compare systems on the same corpus, and treat numbers from a small corpus as relative.
- **The cost of a miss.** A legal assistant that misses the one clause limiting liability has failed. A shopping search that misses one of forty relevant products has not.

## Evaluating chunking, hybrid search and reranking changes

The retrieval eval is the tool for comparing index and search configurations. Three kinds of change are common.

**Chunking** (chunk size, overlap, attaching headings, how tables are serialised). The labels must survive the change, as discussed above. In the sample, attaching headings keeps the chunk ids, so the comparison is direct.

**Hybrid search** combines keyword search with embedding search. Keyword search is strong on exact identifiers such as "FY25", ticker symbols and clause numbers; embedding search is strong on paraphrase. Evaluate each alone and then the combination, by slice.

**Reranking** fetches a larger candidate list (say 50) with a fast retriever and reorders it with a slower, more accurate model, keeping the top 5. A reranker can only reorder what the first stage found. So measure two numbers: first-stage recall at the candidate size (the ceiling), and recall@5, MRR and nDCG after reranking. If recall@50 before reranking is 0.70, no reranker will lift recall@5 above 0.70, and the money belongs in the first stage. Exercise 2 builds this.

For every change, use the run comparison from Chapter 3 and read the questions that got worse, and not only the mean.

## Cheap relevance labels: synthetic questions and their bias

Labelling chunks by hand is slow. The common shortcut is synthetic data (generated test data, Chapter 4): show a model one chunk, ask it to write a question that the chunk answers, and record that chunk as the relevant one. You get a labelled pair per chunk for the price of one model call.

The bias is that a model writing a question from a passage tends to reuse the passage's words. Keyword and embedding search both find such questions easily. `python3 -m ch09.synthetic_bias` generates one question per chunk with a scripted question writer that behaves this way and evaluates both retrievers:

```
syn-nw-01: What are the details behind this statement: Nordwind delivered a strong third quarter?
syn-nw-02: What was Cloud in Q3 FY25?
syn-nw-03: What was Gross margin % in Q3 FY25?

human-written questions (30)
retriever              recall@1     recall@5  precision@5          mrr       ndcg@5
keyword                    0.28         0.60         0.13         0.43         0.52
improved                   0.68         0.98         0.21         0.82         0.89

synthetic questions (36)
retriever              recall@1     recall@5  precision@5          mrr       ndcg@5
keyword                    0.94         1.00         0.20         0.97         0.98
improved                   0.97         1.00         0.20         0.99         0.99
```

On synthetic questions the weak baseline looks nearly perfect and the two retrievers look the same. A team with only the synthetic set would conclude that retrieval is solved.

The scripted writer exaggerates the effect, and the direction is real. To reduce it, instruct the generator to paraphrase as a user who has not seen the document, have a person review a sample, and keep a human-written set as the reference. Synthetic sets also contain no multi-hop and no unanswerable questions unless you build them deliberately. Use synthetic questions for coverage and human questions for the number you report.

## Evaluating the generator

Now hold retrieval fixed and judge what the model did with the context it received. There are five properties worth separating.

**Groundedness**, also called **faithfulness**: every claim in the answer is supported by the retrieved context. This is the direct measure of hallucination in a RAG system. It is judged against the context and not against the truth. An answer can be grounded and wrong, if the context was outdated, and correct and ungrounded, if the model added a true fact from its training data that you cannot verify.

**Answer relevance**: the answer addresses the question that was asked. A response that accurately reports total revenue when asked about cloud revenue is grounded and irrelevant.

**Completeness**: the answer contains everything the question called for. Asked for revenue in both years, it gives both. This needs a reference answer or a list of required facts.

**Correct refusal**: when the context lacks the answer, the system says so. This needs unanswerable questions in the eval set, and it has two error directions: answering when it should refuse, and refusing when the answer was in the context.

**Citation accuracy**: for each sentence, the passage it cites supports it. A correct sentence that cites the wrong passage fails.

### Claim-by-claim checking

Asking a judge (a model used as a scorer, Chapter 6) "is this answer grounded, yes or no" works poorly for answers with several sentences. One unsupported number hides among four supported ones and the judge passes the whole thing. The reliable method is to split the answer into claims and check each one alone:

1. Decompose the answer into individual claims.
2. For each claim, ask the judge whether the context supports it.
3. Groundedness = supported claims / total claims.

The judge prompt is narrow and asks for one word:

```python
CLAIM_PROMPT = """You are checking one claim against source passages.

Passages:
{context}

Claim: {claim}

Is every part of the claim stated in, or directly computable from, the passages?
Do not use outside knowledge. Reply with one word: SUPPORTED or UNSUPPORTED."""
```

and the scorer loops over claims:

```python
def groundedness(judge: Model, answer: str, context: list[Chunk]) -> tuple[float, list[str]]:
    if is_refusal(answer):
        return 1.0, []  # a refusal makes no claims
    claims = [text for text, _ in split_sentences(answer)]
    unsupported = [c for c in claims if not claim_supported(judge, c, context)]
    return 1 - len(unsupported) / len(claims), unsupported
```

Three limits of this code. It treats each sentence as one claim; production systems use a model call for the decomposition, because one sentence can hold several claims. A refusal scores 1.0 because it makes no claims, so groundedness alone rewards a system that refuses everything and must be paired with correctness. And the offline judge is a `ScriptedModel` that replays verdicts written by hand for each sentence the scripted generator can produce. It is a perfect judge, and a real one is not: calibrate a live groundedness judge against human labels (Chapter 6) on a hundred or so claims, and expect the most disagreement on numeric claims.

### Citation checking

Citation accuracy turns out to be groundedness with the context narrowed to the cited passages. For each sentence, take only the chunks it cites and ask the same question. A plain code check goes first: a citation to a chunk that was never retrieved is invalid without asking any model.

```python
for text, cites in sentences:
    if not cites:
        problems.append(f"no citation: {text}")
    elif missing := [c for c in cites if c not in retrieved]:
        problems.append(f"cites {missing}, which was not retrieved: {text}")
    elif not claim_supported(judge, text, [chunks[c] for c in cites]):
        problems.append(f"{cites} does not support: {text}")
```

## End-to-end evaluation and attribution

The end-to-end check asks whether the final answer is right. In the sample it is a contains check: every expected fact string must appear, and for unanswerable questions the system must refuse. With free-form reference answers you would use a reference-based judge (Chapter 6) in its place.

The valuable step is combining the per-stage scores into a cause for each wrong answer. The logic is a short decision list:

```python
def attribute(result: CaseResult) -> str:
    passed = {s.name: s.passed for s in result.scores}
    if passed["correct"]:
        return "ok"
    if not answerable(result.case):
        return "generation: should have refused"
    if not passed["retrieval_hit"]:
        if is_refusal(result.output.answer):
            return "retrieval: miss, model refused"
        return "retrieval: miss, model answered anyway"
    if not passed["grounded"]:
        return "generation: unsupported claim"
    return "generation: grounded but wrong"
```

The rule is: if the answer chunk was not in the context, the failure belongs to retrieval, whatever the generator then did. Only when retrieval succeeded do you look for a generation cause. `python3 -m ch09.rag_report` runs the full pipeline with both retrievers. The generator is scripted, with planted errors that depend on which chunks reach the prompt:

```
=== keyword: 33 questions ===
end-to-end correct   48%
retrieval hit@5      17/30 answerable questions
fully grounded       26/33
citations all valid  24/33
on topic             32/33

Attribution of wrong answers:
   1  generation: grounded but wrong           q30
   1  generation: should have refused          q33
   2  generation: unsupported claim            q26 q27
   6  retrieval: miss, model answered anyway   q11 q12 q16 q18 q28 q29
   7  retrieval: miss, model refused           q13 q15 q17 q21 q22 q23 q25

Correct answers with a defect:
  q04  cites ['bl-10'], which was not retrieved: The new agreement with the drivers' union raises wages 4.5% in the first year.
  q09  ['hf-01'] does not support: Halden's net debt was $2.1 billion at quarter end.
  q10  This was the largest quarterly buyback in the company's history.

=== improved: 33 questions ===
end-to-end correct   82%
retrieval hit@5      29/30 answerable questions
fully grounded       28/33
citations all valid  26/33
on topic             33/33

Attribution of wrong answers:
   1  generation: grounded but wrong           q30
   2  generation: should have refused          q31 q33
   2  generation: unsupported claim            q26 q27
   1  retrieval: miss, model answered anyway   q28

Correct answers with a defect:
  q04  cites ['bl-10'], which was not retrieved: The new agreement with the drivers' union raises wages 4.5% in the first year.
  q09  ['hf-01'] does not support: Halden's net debt was $2.1 billion at quarter end.
  q10  This was the largest quarterly buyback in the company's history.
```

In the baseline, 13 of 17 wrong answers are retrieval misses. No prompt change can fix those. Seven are refusals, which is the generator behaving correctly given bad context. In the other six the model answered anyway from a near-miss chunk: for q11 it reported total revenue when asked for cloud revenue.

With the improved retriever, accuracy goes from 48% to 82%, and four things in the report deserve attention:

- **q26 and q27 were always generation failures.** The table chunk was retrieved, and the model wrote "an increase of 47% year over year" (it subtracted 365 from 412 and called the difference a percentage) and "net income rose from $88 million a year ago to $109 million" (it swapped the columns).
- **q30 is grounded and wrong.** Two chunks give full-year guidance: the Q3 call raised it to $2.46–2.48 billion, and the older Q2 call said $2.40–2.44 billion. Both were retrieved, and the model quoted the stale one and cited it correctly. Groundedness passes. Only the end-to-end check catches it.
- **q31 is a regression caused by better retrieval.** The question asks about revenue in Japan, which is not in the corpus. The baseline retrieved nothing relevant and the model refused. The improved retriever found the regional table, and the model reported the Asia-Pacific figure as Japan's. Better recall brings more near-miss chunks into the context, which is why you rerun the whole eval after a retrieval change.
- **Three correct answers have defects.** q10 appends a claim that appears nowhere in the context. q04 cites a chunk that was not retrieved, and q09 cites a retrieved chunk that does not contain the figure. End-to-end accuracy counts all three as passes.

Attribution by rule is a starting point. If the answer chunk sat at position 5 behind four distractors and the model used a distractor, the rule says generation and the practical fix may be ranking. Use the table to sort failures into piles for error analysis (Chapter 8), then read the piles.

## Case: Kvartal, continued

Kvartal's team builds the same report on their 300 questions. Splitting by slice, recall@5 is 94% on the 180 questions answered from prose and 62% on the 120 questions that need a number from a table. That is 46 table questions and 11 prose questions where the answer chunk never reached the model. Of those 57, 54 were answered wrong (three were right because another chunk repeated the figure). So 54 of the 78 wrong answers, 69%, are retrieval misses that no prompt change could fix.

Reading the missed table chunks shows the cause from this chapter's sample: the chunker split tables from their headings, and the tables use abbreviations the questions do not. The team changes indexing to attach the document title and table caption to every table chunk and adds keyword search alongside embedding search. Table recall@5 rises from 62% to 91%, prose stays at 95%, and end-to-end accuracy rises from 74% to 85% (255 of 300).

The remaining 45 wrong answers are now mostly generation: 18 retrieval misses and 27 generation failures. A claim-level groundedness judge, first calibrated on 100 claims labelled by the analysts (it agreed with them on 93), shows that 16 of the 27 are unsupported claims in year-over-year comparisons: a wrong percentage, swapped periods, or percent confused with percentage points. Six more are stale-document conflicts, and five are miscellaneous. The team changes the prompt to quote both figures before stating a change and moves the percentage arithmetic into code. Twelve of the sixteen comparison errors are fixed, and accuracy reaches 89%.

The team now tracks four numbers per release: recall@5 by slice, groundedness, refusal accuracy on unanswerable questions, and end-to-end accuracy.

## Example: citation accuracy at Lexa

Lexa answers questions over contracts and shows the source clause beside each sentence. Its lawyers check the cited clause before relying on an answer. On a 200-question eval set, reviewing lawyers judge 91% of answers correct. A citation check shows that only 78% of answers have every sentence supported by the clause it cites.

The 13-point gap is answers that are right and point to the wrong place. Two patterns account for most of it: citing the definitions clause where a term is defined in place of the operative clause that creates the obligation, and citing an adjacent sub-clause. For Lexa these count as failures. A lawyer who opens the cited clause and does not find the claim either wastes time searching or stops trusting the product. The team's release metric becomes "correct and correctly cited", which starts at 78%, and the fix is in generation: the prompt now requires quoting the supporting words from the cited clause, which a code check can verify by string matching before any judge runs.

Whether a correct answer with a wrong citation is a failure is a product decision. Decide it explicitly and encode it in the scorer.

## Special cases

**Multi-hop questions** need facts from two or more chunks ("what share of revenue growth came from the acquisition" needs the growth figure and the acquisition's contribution). Label all required chunks and use recall, and not hit rate: retrieving one of two is a miss for the purpose of answering. In the sample, q28 still fails with the improved retriever because only one of its two chunks is in the top 5.

**Tables and numbers.** Retrieval is harder, as shown, and generation errors change character: misread rows and columns, unit confusion (millions and billions), and arithmetic. Score numeric answers with tolerance and normalisation (Chapter 5) and not string match, and include comparison and calculation questions, because that is where groundedness breaks.

**Stale or conflicting documents.** Include questions where an old and a new document disagree, and label which is correct as of when. Groundedness will not catch a faithful quote of the stale passage, so you need a reference answer. Exercise 3 adds a freshness filter and checks that the eval sees the fix.

**Questions with no answer in the corpus.** Measure refusal in both directions and report both: the share of unanswerable questions correctly refused, and the share of answerable questions wrongly refused.

**Permission-filtered search.** In products where users see only some documents, retrieval runs with a filter. Add test cases with a user identity and assert in code that no chunk outside the user's access list appears in the context; a single failure blocks release. Measure recall only against the chunks that user may see.

## Tool walkthrough: Ragas

Ragas is an open-source Python library of ready-made RAG metrics. It replaces the scorer layer of this chapter: `metrics.py` and `judges.py`. It does not replace your dataset, your labels or the attribution logic. Alternatives with overlapping metric sets include DeepEval and TruLens.

I checked the Ragas documentation in November 2026 (pages listed below) and ran part of this walkthrough with Ragas 0.4.4. The ID-based retrieval metrics need no model, so that part was executed. The LLM-based faithfulness call needs a model API key and was written from the documentation and not executed for this book.

**Retrieval, by chunk id.** `IDBasedContextRecall` and `IDBasedContextPrecision` take the retrieved ids and the reference ids:

```python
from ragas.dataset_schema import SingleTurnSample
from ragas.metrics import IDBasedContextPrecision, IDBasedContextRecall

sample = SingleTurnSample(
    retrieved_context_ids=retriever.search(case.input, 5),
    reference_context_ids=sorted(answer_chunks(case)),
)
recall = await IDBasedContextRecall().single_turn_ascore(sample)
precision = await IDBasedContextPrecision().single_turn_ascore(sample)
```

`code/ch09/ragas_walkthrough.py` runs both over the sample and prints them beside the hand-written versions. This is the real output:

```
retriever           recall  precision
keyword   ragas       0.60       0.14
          by hand     0.60       0.13
improved  ragas       0.98       0.21
          by hand     0.98       0.21
```

Recall matches. Precision differs for the keyword retriever, and the reason is instructive: Ragas divides by the number of chunks actually retrieved, while `precision_at_k` divides by k, and the keyword retriever sometimes returns fewer than five. Two tools with the same metric name can disagree on a definition, so check before comparing numbers across them. In version 0.4.4 these two classes print a deprecation warning saying the import from `ragas.metrics` will be removed in version 1.0 with no direct equivalent in the newer `ragas.metrics.collections` API, so they may not last.

**Retrieval, without chunk labels.** Ragas also offers LLM-based versions. `ContextRecall` takes a reference answer in place of labelled chunks: it splits the reference into claims and checks whether the retrieved context supports each one. That suits teams with reference answers and no chunk labels. `ContextPrecision` has a misleading name: according to the documentation it is a rank-aware score (the mean of precision@k at each relevant position), so it behaves more like MRR and nDCG than like `precision_at_k`. The list of available metrics I checked does not include MRR or nDCG by those names; keep your own.

**Faithfulness.** This is the chapter's groundedness. The documentation describes the same three steps: break the response into claims, check each against the retrieved context, divide supported by total.

```python
from openai import AsyncOpenAI
from ragas.llms import llm_factory
from ragas.metrics.collections import Faithfulness

scorer = Faithfulness(llm=llm_factory("gpt-4o-mini", client=AsyncOpenAI()))
result = await scorer.ascore(
    user_input="How did Nordwind's cloud revenue change year over year?",
    response=(
        "Nordwind's cloud revenue rose from $365 million a year ago to $412 million. "
        "That is an increase of 47% year over year."
    ),
    retrieved_contexts=[chunks["nw-02"].text, chunks["nw-01"].text],
)
print(result.value)
```

The model name is the one in the documentation's example. The hand-written judge scores this answer 0.5 (one of two claims unsupported). I did not run the Ragas call, so I cannot tell you what it returns. What Ragas adds over `judges.py` is claim decomposition done by a model. It does not remove calibration: its judge is still a model whose verdicts you compare with human labels on your data.

**Answer relevance.** Ragas's `AnswerRelevancy` works differently from the yes/no judge in this chapter. Per the documentation, it generates several questions from the answer and averages the embedding similarity between those and the original question, so it needs an embedding model as well as an LLM.

I did not find a citation-accuracy metric in the list of available metrics, so the citation checker stays hand-written.

Documentation checked, November 2026:

- https://docs.ragas.io/en/stable/concepts/metrics/available_metrics/
- https://docs.ragas.io/en/stable/concepts/metrics/available_metrics/context_recall/
- https://docs.ragas.io/en/stable/concepts/metrics/available_metrics/context_precision/
- https://docs.ragas.io/en/stable/concepts/metrics/available_metrics/faithfulness/
- https://docs.ragas.io/en/stable/concepts/metrics/available_metrics/answer_relevance/

## Common mistakes

- **Measuring only end to end.** You cannot tell an index problem from a prompt problem, and you tune the wrong one.
- **Not logging retrieved chunk ids.** Without them, neither attribution nor groundedness can be computed after the fact. Log ids, order and scores in every trace.
- **Reporting one average.** Overall recall@5 of 0.60 hid a table slice at 0.42 and a prose slice at 1.00.
- **Trusting synthetic questions for the headline number.** They reuse document wording and make retrieval look solved.
- **Treating groundedness as correctness.** A faithful quote of a stale document is grounded and wrong; a system that refuses everything is perfectly grounded.
- **Judging the whole answer in one call, or with an uncalibrated judge.** Unsupported claims hide among supported ones.
- **Leaving out unanswerable questions.** You then cannot see a retrieval change that increases confident wrong answers.
- **Changing chunking and comparing against old labels.** The chunk ids no longer mean the same thing.

## Summary

RAG fails in two places, so you evaluate in two places. Retrieval evals compare the ranked chunk ids with labelled relevant chunks using recall@k (the ceiling on what generation can do), precision@k, MRR and nDCG; they need no model and should be reported by slice. Generation evals hold the context fixed and judge groundedness claim by claim, plus relevance, completeness, refusal and citation accuracy. An end-to-end check gives the number users experience, and attribution assigns each wrong answer to a stage so that you fix the right thing. In the sample, as at Kvartal, most wrong answers were retrieval misses on tables, and fixing retrieval exposed the generation failures behind them.

## Terms introduced

- **RAG (retrieval-augmented generation)**: answering a question by first retrieving relevant passages from your own documents and then having a model answer using those passages.
- **retrieval**: the step that finds the pieces of a document collection most likely to help answer a query.
- **chunk**: a passage of a document, split out so that it can be indexed, retrieved and cited on its own.
- **embedding**: a list of numbers produced by a model to represent a text's meaning, so that similar texts have similar numbers.
- **context**: the retrieved chunks placed in the prompt for the model to answer from.
- **top-k**: the k highest-ranked chunks a search returns for a query.
- **hybrid search**: combining keyword search and embedding search and merging their results.
- **reranking**: reordering a first-stage candidate list with a slower, more accurate model before keeping the top few.
- **recall@k**: the fraction of the relevant chunks for a question that appear in the top k results.
- **precision@k**: the fraction of the top k results that are relevant.
- **MRR (mean reciprocal rank)**: the average over questions of 1 divided by the position of the first relevant result.
- **nDCG (normalised discounted cumulative gain)**: a ranking score that sums graded relevance discounted by position and divides by the score of the ideal ordering.
- **groundedness (faithfulness)**: the degree to which every claim in an answer is supported by the retrieved context.
- **hallucination**: a statement a model presents as fact that its sources do not support.
- **answer relevance**: whether an answer addresses the question that was asked, regardless of correctness.
- **citation accuracy**: the fraction of cited sentences whose cited passage actually supports them.
- **multi-hop question**: a question whose answer requires combining facts from two or more chunks.

## Interview questions

**1. Your RAG system's accuracy is stuck at 74%. How do you find out why?**
Separate the stages. For each wrong answer, check whether the chunks containing the answer were in the retrieved context. If not, it is a retrieval failure and no prompt change will fix it. If they were, check groundedness to see whether the model made unsupported claims or misread the context. Report both by question type. Concretely: log retrieved ids, label question-to-chunk pairs, compute recall@k by slice and build an attribution table before touching the prompt.

**2. Explain recall@k, precision@k, MRR and nDCG, and say which you would use for RAG.**
Recall@k is the share of relevant chunks found in the top k; precision@k is the share of the top k that is relevant; MRR averages one over the rank of the first relevant result; nDCG sums graded relevance discounted by position, normalised by the ideal ordering. For RAG, recall@k is primary because a chunk that is not retrieved cannot be used, and it caps end-to-end accuracy. I would add MRR or nDCG when comparing rerankers, since they measure order, and watch precision as a signal of noisy context.

**3. What is groundedness, and how do you measure it?**
It is whether every claim in the answer is supported by the retrieved context. I measure it by splitting the answer into individual claims and asking a judge model, for each claim, whether the context supports it, then taking supported over total. The judge needs calibrating against human labels, especially on numeric claims. Groundedness is not correctness: an answer can be grounded in a stale document and wrong, and a refusal is trivially grounded, so it is always paired with an end-to-end correctness check.

**4. How do you get relevance labels cheaply, and what is the risk?**
Generate a question from each chunk with a model and treat that chunk as the relevant one. The risk is that generated questions reuse the chunk's wording, which makes retrieval look far better than it is on real user phrasing, and they include no multi-hop or unanswerable questions. I would instruct the generator to paraphrase, review a sample, seed from real queries where possible, and keep a smaller human-written set as the reference number.

**5. You add a reranker and recall@5 does not improve. What do you check?**
First-stage recall at the candidate-list size. A reranker only reorders what the first stage returned, so if recall@50 from the first stage is 0.70, recall@5 after reranking cannot exceed 0.70. If the ceiling is the problem, fix the first stage (chunking, hybrid search, query rewriting). If the ceiling is high and recall@5 is still low, the reranker is the issue; look at MRR and nDCG and read the failures.

**6. A retrieval improvement raised recall but users report more confident wrong answers. What happened?**
Better recall also brings more near-miss chunks into the context. For questions with no answer in the corpus, the old system retrieved nothing useful and refused; the new one retrieves something adjacent and the model answers from it. The eval set needs unanswerable questions with refusal as the expected behaviour, and the full generation eval must be rerun after any retrieval change.

**7. In a product with citations, is a correct answer with a wrong citation a failure?**
It depends on what the citation is for, and in domains where people verify against the source, such as legal work, yes. The user opens the cited passage, does not find the claim, and either loses time or loses trust. I would score citation accuracy per sentence by checking whether the cited passage alone supports the sentence, add a code check that cited ids were actually retrieved, and report "correct and correctly cited" as the release metric.

## Exercises

Solutions are in `code/ch09/solutions/`.

1. **Hit rate against recall.** Implement hit rate@k (1 if any relevant chunk is in the top k, else 0) and compare it with recall@5 for both retrievers, overall and on the `multi_hop` slice. Explain the difference you see. Solution: `ex1_hit_rate.py`.
2. **Add a reranker.** Build a two-stage retriever that takes the top 10 from `keyword+headings` and reorders them with the improved retriever's scoring. Report first-stage recall@10, then recall@5, MRR and nDCG@5 before and after. Which numbers can a reranker move, and what bounds them? Solution: `ex2_rerank.py`.
3. **Fix the stale-document failure.** Question q30 fails because the Q2 guidance chunk is retrieved alongside the Q3 one. Add a filter that drops a chunk when a newer document from the same company has the same section, rerun the report, and confirm that q30 passes and nothing else regresses. Then describe a question for which this filter would be wrong. Solution: `ex3_freshness.py`.
