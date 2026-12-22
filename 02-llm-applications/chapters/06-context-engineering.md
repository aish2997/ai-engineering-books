# Chapter 6: Context engineering

**What you will learn**

- Why the context window is a budget, what competes for it, and how to count a request before you send it.
- How answer quality changes as the window fills, and where in a long prompt a model is most likely to miss something.
- Three ways to improve a context: select the relevant parts, compress what you can afford to lose detail from, and structure what remains with labels and sources.
- How ordering and a quote-first instruction help when you do send a long document.
- How to choose between long context and retrieval, how to combine them, and how the choice interacts with prompt caching.
- How to measure whether a context change helped.

A model knows two kinds of things: what it absorbed in training, and what is in the request in front of it. It knows nothing about your contract, your customer or your codebase unless the request contains it. The context window, from chapter 1, is the maximum number of tokens a model can take in one request, input and output together. For your task, the contents of that window are the model's entire knowledge of the situation.

**Context engineering** is deciding what goes into the window for each request, in what form and in what order. Chapter 3 was about the instructions. This chapter is about everything else in the prompt, which in most real features is far larger than the instructions: documents, history, examples, tool results.

Current windows are large enough that you can paste in a whole contract. The chapter's argument is that you often should not, and that when you do, layout matters.

All code is in `code/ch06/` and runs from the `code/` folder. The running example is Lexa, a legal assistant that answers lawyers' questions about contracts. The contract in `code/ch06/data/contract.md` is fictional and written for this book. Nothing in this chapter is legal advice.

## The window is a budget

Every request to a model is assembled from parts, and each part costs tokens:

- **Instructions**: the system prompt and any rules for the output.
- **Examples**: few-shot examples (worked input and output pairs, from chapter 3).
- **Documents**: the material the answer should come from.
- **Conversation history**: earlier turns, resent every time because the API is stateless.
- **Tool definitions and tool results**: chapter 5 showed that both are resent on every call of a loop.
- **The output**: the answer, plus any reasoning the model does first, comes out of the same window.

A **context budget** is an explicit allocation of the window among those parts, with a check that the total fits. `ch06/budget.py` is a small version:

```python
@dataclass
class Budget:
    """Token counts for the parts of one request, checked against a context window."""

    window: int
    reserved_for_output: int
    parts: dict[str, int] = field(default_factory=dict)

    def add(self, name: str, tokens: int) -> None:
        self.parts[name] = self.parts.get(name, 0) + tokens

    @property
    def remaining(self) -> int:
        return self.window - self.reserved_for_output - self.input_tokens

    def check(self) -> None:
        if self.remaining < 0:
            raise OverBudget(f"over the window by {-self.remaining:,} tokens")
```

Lexa's real contract is 90 pages. The file in the repository is a condensed stand-in: 25 clauses, about 3,560 words, roughly eight pages, short enough to read and to run offline. The script budgets a request for both sizes. For the 90-page contract it uses 2,250 tokens per page, the middle of the 1,500 to 3,000 tokens of text per page that Anthropic's PDF documentation gives as typical (checked 1 December 2026).

```text
$ python -m ch06.budget
The book's 25-clause contract, 200,000-token window
  instructions                       86    0.0%
  worked examples (3)               900    0.4%
  contract                        5,485    2.7%
  conversation so far (6 turns)    1,800    0.9%
  question                           30    0.0%
  reserved for the output         2,000    1.0%
  total                          10,301    5.2% of a 200,000-token window
  fits, 189,699 tokens to spare

A 90-page contract, 200,000-token window
  instructions                       86    0.0%
  worked examples (3)               900    0.4%
  contract                      202,500  101.2%
  conversation so far (6 turns)    1,800    0.9%
  question                           30    0.0%
  reserved for the output         2,000    1.0%
  total                         207,316  103.7% of a 200,000-token window
  DOES NOT FIT: over the window by 7,316 tokens

A 90-page contract, 1,000,000-token window
  instructions                       86    0.0%
  worked examples (3)               900    0.1%
  contract                      202,500   20.2%
  conversation so far (6 turns)    1,800    0.2%
  question                           30    0.0%
  reserved for the output         2,000    0.2%
  total                         207,316   20.7% of a 1,000,000-token window
  fits, 792,684 tokens to spare
```

The figures for examples and history are placeholders to show the shape of the table. Window sizes vary by model and change with new releases; 200,000 and 1,000,000 tokens are both sizes listed for current Claude models in Anthropic's SDK reference (its model table was dated 3 November 2026). Read the current number from your provider's documentation.

The table shows three things. One document dwarfs everything else in the request. The same request fits one model and not another. And the output must be reserved for: if the input fills the window, the answer is cut off, and you see it as a `max_tokens` stop reason (chapter 2).

Fitting is the minimum requirement. The request in the third block fits with room to spare, and the rest of this chapter is about why it may still be the wrong request to send. Every token in the window is paid for on every call, takes time to process, and competes with every other token for the model's attention.

## Counting tokens before you send

You cannot budget what you cannot measure. **Token counting** means finding out how many tokens a request will use before you send it.

There are two ways to do it.

**Estimate.** The book's `estimate_tokens` divides the character count by four. It needs no network and is good enough to compare two designs. It is not accurate. The real count depends on the model's tokenizer, and it differs by language and by content: code, numbers and legal boilerplate all tokenize differently from plain prose. Anthropic's token counting page, for example, says its newer models produce approximately 30 percent more tokens for the same text than its earlier ones. Treat every token figure in this chapter's offline output as a rough stand-in, likely an underestimate.

**Ask the provider.** The major providers have an endpoint that takes a request and returns its exact input token count for a named model, without running the model. The tool walkthrough uses Anthropic's. Use it when the number matters: when you are close to the window, when you are estimating a feature's cost, or when you are enforcing a per-request limit.

Count the request, not the document. Instructions, tool definitions and message formatting all add tokens. And count for the model you will call; a tokenizer library from one provider gives wrong numbers for another provider's model.

In production, count at the point where the request is assembled, and decide in code what happens when it is over budget: drop the oldest history, select fewer documents, or refuse. Discovering the limit from a provider error in front of a user is the alternative.

## Case: Lexa reads the whole contract

Lexa's first version does the obvious thing. It puts the question and the whole contract into one prompt:

```python
def question_first(contract: str, question: str) -> tuple[str, str]:
    """The naive layout: question on top, then the whole contract."""
    return SYSTEM, f"Question: {question}\n\nContract:\n{contract}"
```

A lawyer asks how much notice the customer, Brightwater, must give to terminate for convenience. The contract has two clauses that are easy to confuse. Clause 3.2 says the agreement renews automatically unless a party gives notice of non-renewal at least 60 days before the end of the term. Clause 13.1 says Brightwater may terminate for convenience after the first 12 months on at least 90 days' written notice. The correct answer is 90 days. Clause 3 is on the first page; clause 13 is in the middle.

```text
$ python -m ch06.lost
Q: How much notice must Brightwater give to terminate the agreement for convenience?

--- whole contract, question first  (5,551 input tokens) -> wrong
Brightwater must give written notice at least 60 days before the end of the then-current term (clause 3.2). 

--- whole contract, question last  (5,581 input tokens) -> wrong
Brightwater must give written notice at least 60 days before the end of the then-current term (clause 3.2). 

--- 3 selected clauses, labelled, quote first  (906 input tokens) -> correct
<quotes>
[13.1] "Brightwater may terminate this Agreement for convenience at any time after the first twelve (12) months of the Initial Term by giving Corvane at least ninety (90) days' written notice."
</quotes>
<answer>Brightwater must give at least 90 days' written notice, and only after the first 12 months of the Initial Term (clause 13.1).</answer> 

clauses selected: ['13 Termination', '17 Warranties', '18 Indemnification']
```

The first answer is the dangerous kind of wrong. It is fluent, it cites a real clause, and the clause says what the answer claims. It answers a different question. A lawyer who acts on it serves notice a month late. The third context, built later in this chapter, is one sixth of the size and produces the right answer.

### A note on the scripted reader

This behaviour is scripted, and you should know exactly how. Offline, the model is `reader_policy` in `ch06/reader.py`. It does not read. It looks the question up in `data/questions.json` to learn which clauses hold the answer and which clause looks similar, then inspects the prompt it was given and applies these rules:

1. If a needed clause is not in the prompt, it replies `NOT IN CONTEXT` when the prompt allows that, and otherwise answers from a similar-looking clause or invents something plausible.
2. In a large context (over 3,000 estimated tokens), a clause is "buried" unless it starts in the first 15% of the prompt or near the end. If the answer is buried and a similar-looking clause is present, the reader answers from the similar clause.
3. Putting the question after the document widens the well-attended zone at the end, from the last 15% to the last 30%.
4. An instruction to quote first makes the reader find a buried clause. But when the answer needs two clauses and the context is large, it quotes the first and stops.
5. In a small context it answers correctly.

Those rules imitate effects that are documented, described in the next section. The thresholds are mine, scaled down so that an eight-page contract shows them. The numbers in this chapter are therefore **illustrations of the workflow, not measurements of any model**. A current large model would very likely answer all of these questions correctly on a contract this short. The effects appear on real systems at larger sizes and on harder questions, and how strongly depends on the model and the task. Set `AIBOOK_LIVE=1` to run the same prompts against a real model and see what yours does.

## Why more context can give worse answers

Two findings explain why a request that fits can still be answered badly.

**Lost in the middle** is the tendency of a model to use information at the beginning and end of a long context more reliably than information in the middle. Liu and colleagues measured it in 2023 ("Lost in the Middle: How Language Models Use Long Contexts", published in Transactions of the ACL, https://arxiv.org/abs/2307.03172). In multi-document question answering, accuracy was highest when the relevant document was first or last in the context and dropped when it was in the middle, including for models built for long contexts.

**Context rot** is the broader pattern: a model's reliability falls as its input grows, even when the task stays the same. The name comes from a 2025 report by Chroma (Hong, Troynikov and Huber, "Context Rot: How Increasing Input Tokens Impacts LLM Performance", https://www.trychroma.com/research/context-rot), which tested 18 models and found that performance became less dependable as input length increased, including on simple tasks.

Both studies used models that are now old, and newer models are better at this. Neither effect has been shown to be gone, and you cannot read off a figure for your model and your task. What they give you is a default assumption that holds up in practice: irrelevant text is not neutral. Each extra page is a chance for the model to latch onto something that looks like the answer and is not. In a contract, look-alike passages are everywhere: several notice periods, several liability caps, several definitions of "term".

There is also the plain arithmetic. At $4 per million input tokens (the price of Anthropic's `claude-opus-5-5` on its pricing page, checked 1 December 2026), the 202,500-token contract costs about $0.81 per question in input alone, before any caching. A thousand questions cost $810. Time grows too: a model must process the whole input before it writes the first word of the answer. The scripted model returns instantly, so this chapter shows no latency numbers, but on a live system a request of hundreds of thousands of tokens takes noticeably longer to start answering than one of a few thousand.

So the first version is costly, slow and sometimes wrong. Here are the levers, cheapest first.

## Order the context

If you send a long document, where you put things matters. Two rules cover most cases.

**Put long documents first and the question after them.** Anthropic's prompting guide gives this as its first advice for long-context prompts: long material at the top, with the instructions and the question below it, and it reports that placing the query at the end improved response quality by up to 30 percent in its tests on complex, multi-document inputs (https://platform.claude.com/docs/en/build-with-claude/prompt-engineering/claude-prompting-best-practices, checked 1 December 2026). The intuition is that the model reads the question immediately before it starts to answer.

**Put what matters most where the model attends best**, at the start or the end. If you know which document is most relevant, do not leave it in the middle of a stack of ten.

Using a model well with large inputs in this way has a name, **long-context prompting**: laying out a prompt of tens of thousands of tokens so that the model can find and use what it needs.

```python
def documents_first(contract: str, question: str, quote_first: bool = False) -> tuple[str, str]:
    """The whole contract first, the question after it."""
    ask = f"{QUOTE_FIRST}\n\n" if quote_first else ""
    return SYSTEM, f'<contract title="{TITLE}">\n{contract}\n</contract>\n\n{ask}Question: {question}'
```

In the scripted run, this layout fixes one of the five questions the naive layout got wrong: a question about audit rights, whose clause sits at about four fifths of the way through. It does not fix the termination question, whose clause is in the middle. Ordering helps at the edges. It cannot bring a buried clause to the model's attention.

## Ask for quotes first

The second lever costs one sentence of prompt:

```python
QUOTE_FIRST = (
    "First copy the passages that answer the question, word for word, inside <quotes> tags, "
    "each with its clause number. Then write the answer inside <answer> tags, using only those passages."
)
```

Asking the model to quote the relevant passages before answering turns one hard step into two easier ones. Finding the passages is a search task. Answering from three quoted sentences is a short-context task, and the quotes are now the most recent text the model has read. The same Anthropic guide recommends this for long documents, saying it helps the model focus on the relevant content and ignore the rest.

Quote-first has three more benefits. The quotes make the answer checkable: a reviewer sees the evidence, and code can verify that each quote exists in the source, which is the subject of chapter 10. An empty quotes section is a natural signal that the document does not contain the answer. And you can strip the quotes before display, as `final_answer` does in `reader.py`.

The cost is output tokens. In the comparison below, quote-first answers average 91 output tokens against 29, and output tokens are priced several times higher than input tokens. It is still a small part of the bill when the input is thousands of tokens.

## Select: send only what is relevant

The largest lever is to stop sending the irrelevant pages. **Context selection** means choosing, for each request, the subset of the available material that the request needs.

For a contract, the natural unit is the clause. `ch06/contract.py` splits the text at each numbered heading, and `select_clauses` scores each clause against the question:

```python
def select_clauses(clauses: list[Clause], question: str, k: int = 3) -> list[Clause]:
    """The k clauses that share the most informative words with the question."""
    bags = {c.number: Counter(words(c.title + " " + c.text)) for c in clauses}
    titles = {c.number: set(words(c.title)) for c in clauses}
    n = len(clauses)

    def weight(word: str) -> float:
        containing = sum(1 for bag in bags.values() if word in bag)
        return math.log(n / containing) if containing else 0.0

    def score(c: Clause) -> float:
        return sum(
            weight(w) * (2 if w in titles[c.number] else 1)
            for w in set(words(question))
            if w in bags[c.number]
        )

    best = sorted(clauses, key=lambda c: (-score(c), c.number))[:k]
    return sorted(best, key=lambda c: c.number)
```

A word shared by the question and a clause counts for more when few clauses contain it: "Brightwater" appears everywhere and is worth nothing, while "convenience" appears in two clauses and is worth a lot. A match in the title counts double. The chosen clauses go back into contract order, so that cross-references read naturally.

This is a deliberately crude selector, and it has an obvious weakness: it matches words, not meaning. A question that uses different words from the contract will miss. The case section below shows exactly that.

### RAG in one paragraph

Selecting context by searching for it has a name. **RAG** (retrieval-augmented generation) is the pattern of retrieving the passages relevant to a question from a larger collection and putting them in the prompt, so that the model answers from them. It has two halves: a retrieval step, which is a search problem, and a generation step, which is what this book is about. Production retrieval usually splits documents into chunks, converts each chunk into an embedding (a list of numbers that represents its meaning, so that text with similar meaning can be found even when the words differ), stores those in an index, and often combines that with keyword search and a second ranking pass. `select_clauses` is the smallest possible retriever: one document, keyword scores, no index. Book 3 of this series covers retrieval properly. What belongs here is the other half: what to do with the passages once you have them.

## Structure: label what you send

Selected clauses arrive in the prompt without their surroundings. The model no longer sees that clause 13 came from a particular agreement, or where one clause ends and the next begins. Put that information back explicitly.

```python
def render(clauses: list[Clause]) -> str:
    """Labelled clauses: each one carries its number and title, the contract its name."""
    parts = [f'<contract title="{TITLE}">']
    for c in clauses:
        parts.append(f'<clause number="{c.number}" title="{c.title}">\n{c.text}\n</clause>')
    parts.append("</contract>")
    return "\n".join(parts)
```

Labels do three jobs. They separate documents from instructions, which chapter 3 covered under delimiters. They give the model something to cite: "clause 13.1" is only possible if the number travelled with the text. And when a request holds passages from several documents, the source label is the only thing that prevents a clause from one contract being attributed to another. Anthropic's guide recommends wrapping each document in tags with its source as metadata. The exact tag names do not matter; consistency does. Add whatever a careful human reader would want to know: the document's title, its date, its version, and whether it is the signed copy or a draft.

The `selected` builder puts the pieces together: selected clauses, labelled, then the quote-first instruction, then a rule for what to do when the answer is missing, then the question.

```python
ABSTAIN = "If the text you were given does not answer the question, reply exactly: NOT IN CONTEXT"
```

That last instruction is not optional once you select. Selection can miss, and a model given three irrelevant clauses and no way out will answer anyway.

## Compress: keep the gist, lose the detail

**Context compression** means replacing material with a shorter version of it: a summary of a long document, a few extracted quotes in place of a page, a table of key facts in place of the paragraphs they came from.

`outline` in `ch06/context.py` is the simplest compressor, with no model involved: each clause's number, its title and its first sentence.

```text
$ python -m ch06.compress
whole contract: 5,485 tokens   outline: 1,189 tokens (22%)

12. Data Protection: Corvane processes personal data in the Customer Data only as a processor on Brightwater's documented instructions and only for the purpose of providing the Services.
13. Termination: Brightwater may terminate this Agreement for convenience at any time after the first twelve (12) months of the Initial Term by giving Corvane at least ninety (90) days' written notice.
19. Limitation of Liability: Neither party is liable to the other for loss of profit, loss of business, loss of goodwill, or any indirect or consequential loss.

outline contains 'two (2) times': False
outline contains 'twenty-five percent (25%)': False
outline contains 'shall not exceed the Fees paid': False
```

The outline is about a fifth of the size and tells you what the contract covers. It has also lost the liability cap, the higher cap for data protection breaches, and the early termination charge. Compression always loses something, and you rarely know in advance which detail a future question will need. A summary written by a model has the same problem and adds a second one: the summary can be wrong.

So match the form to the use:

- Compress material the model needs for **orientation**: earlier conversation turns (chapter 7), background on the matter, a map of a long document.
- Keep the **original text** for anything the answer will be checked against. A contract answer must come from the clause, not from a paraphrase of it.
- A useful combination is an outline of the whole document plus the full text of the selected parts. The model sees what exists and reads what matters.

Quote-first answering is itself compression done at the last moment: the model reduces the document to the few sentences that matter, and answers from those.

## Long context, retrieval, or both

You now have two designs for the same feature, and each fails in its own way.

| | Whole document in context | Selected passages |
|---|---|---|
| Cost and time per question | High, grows with the document | Low, roughly constant |
| What can go wrong | The model misses or confuses something that is present | The selector leaves out something that is needed |
| Questions it suits | Ones that need the whole document: "summarise the risks", "what is unusual here" | Ones answered by a few passages: "what is the notice period" |
| What you build | Little | Splitting, a selector, tests for the selector |
| Document size limit | The window | None |

When a selected-passage system gives a wrong answer, check the selection first. If the right passage never reached the model, no prompt change will fix it. This is why the abstain rule matters: it turns a selection miss from a wrong answer into a visible signal.

That signal makes a combination possible. Try the small context first; when the model says the answer is not there, fall back to the whole document with quote-first:

```python
def with_fallback(first: Design, second: Design) -> Design:
    """Try `first`; if the model says the answer is not in the context, run `second`."""

    def run(model: Model, item: dict) -> Outcome:
        outcome = first(model, item)
        if outcome.verdict != "abstained":
            return outcome
        retry = second(model, item)
        return Outcome(retry.verdict, outcome.replies + retry.replies)

    return run
```

Most questions take the cheap path, and the expensive path runs only when needed. Other combinations work on the same principle: retrieve generously and let a long-context model sort through twenty passages; or send the outline plus selected clauses; or, for a question that asks about the document as a whole, skip retrieval and send everything.

## Keep the layout cacheable

One more consideration affects layout. Chapter 8 covers prompt caching: a provider can store the processed beginning of a prompt and charge much less when a later request starts with exactly the same text. The match is on the exact prefix. Anything that differs between requests ends the reusable part at that point.

So the order of a prompt decides how much of it can be reused. `ch06/layout.py` builds the same layouts for two different questions and measures the identical opening stretch:

```text
$ python -m ch06.layout
layout                              request  shared prefix   share
whole contract, question first        5,551             42      1%
whole contract, question last         5,581          5,560    100%
3 selected clauses                      906             73      8%
```

With the question first, two requests differ after 42 tokens and the whole contract is reprocessed at full price each time. With the question last, everything up to the question is identical. The rule is: **stable content first, variable content last.** Instructions and documents that do not change go at the top; the question, the date and anything per-user go at the bottom. It is the same layout the ordering section recommended for quality.

Selection works against caching. Each question selects different clauses, so little is shared beyond the system prompt. This changes the comparison between the two designs. If many questions are asked about one contract within a short time, the whole contract with caching can cost less per question than the uncached price suggests, and it avoids selection misses. If questions are spread across thousands of documents, there is little to reuse and selection wins. Work out the cost for your own traffic; chapter 8 shows the arithmetic.

## Measure the change

Each lever in this chapter is a claim that some change improves the answers. Check each one the way chapter 3 checked prompt changes: a fixed set of questions with known answers, run against every design.

`data/questions.json` has 12 questions about the contract, each with the facts a correct answer must contain. `grade` marks an answer correct if it contains them, abstained if it is `NOT IN CONTEXT`, and wrong otherwise. Containment is a crude scorer, and 12 questions is a small set; Book 5 covers evaluation properly. It is enough to compare designs.

```text
$ python -m ch06.compare
design                         correct  wrong  abstain  calls  in tok/q  out tok/q  $/1,000 q
A whole, question first           7/12      5        0     12     5,549         29      22.78
B whole, question last            8/12      4        0     12     5,579         29      22.90
C whole, quote first             11/12      1        0     12     5,626         91      24.33
D selected (3), quote first      11/12      0        1     12       881         79       5.12
E selected, fall back to C       12/12      0        0     13     1,351         95       7.30

A: q01 wrong, q02 wrong, q05 wrong, q08 wrong, q10 wrong
B: q01 wrong, q02 wrong, q05 wrong, q10 wrong
C: q05 wrong
D: q10 abstained
E: all correct
```

These are scripted results, as explained above, and the costs are for the eight-page contract at the price quoted earlier. Scale the first three rows by about 37 for the 90-page contract: roughly $0.81 a question. The selected rows barely change with document length, because three clauses are three clauses.

Read the second table, not just the totals.

- **A to B** fixed q08 by moving the question to the end.
- **B to C** fixed q01, q02 and q10: quoting first found the buried clauses. q05 still fails. It asks for two facts from two clauses (the uptime commitment and the cap on service credits), and the reader quotes the first clause and stops. Multi-part questions over long contexts are a known weak spot. Splitting the question or selecting first both help.
- **C to D** cut the input by a factor of six and fixed q05. It also changed q10 from correct to abstained. q10 asks whether Brightwater can "walk away early", and the contract says "terminate for convenience". The keyword selector found no shared words and left clause 13 out. The model abstained because the prompt told it to.
- **D to E** sent that one question to the whole contract, at the price of one extra call across the set.

Two cautions. The number of clauses to select, three, was tuned on these same 12 questions, and exercise 1 shows that four would have caught q10. That is fitting to the test set; on new questions some other phrasing will miss, which is why the fallback is worth having. And exercise 2 removes the abstain instruction: the same miss then produces a confident answer that Brightwater can leave on 30 days' notice at no charge, which appears nowhere in the contract.

Lexa ships design E. On this set it answers every question, at about a third of the cost of sending the whole contract. On the 90-page original the gap is much larger, since the selected path stays near a thousand tokens.

## Tool walkthrough: Anthropic token counting and document blocks

Two parts of this chapter's code have direct equivalents in a provider API: `estimate_tokens`, and the hand-built `<contract>` wrapper. This walkthrough uses the Anthropic Python SDK. The code follows Anthropic's SDK reference and documentation pages for token counting, PDF support and citations (under https://platform.claude.com/docs/en/build-with-claude/, checked 1 December 2026) and was **not executed** for this book, because it needs an account and credentials. The file is `ch06/anthropic_walkthrough.py`.

**Token counting.** `client.messages.count_tokens` takes the same arguments as a real request and returns the input token count for the named model without running it:

```python
client = anthropic.Anthropic()  # reads the API key from the environment

def count(messages: list[dict], system: str = SYSTEM) -> int:
    """Exact input-token count for a request, without running the model."""
    return client.messages.count_tokens(model=MODEL, system=system, messages=messages).input_tokens
```

This replaces `estimate_tokens`. The documentation says the endpoint accepts system prompts, tools, images and PDFs, that the count is an estimate which may differ slightly from the billed figure, that it is free to use, and that it has its own rate limit, separate from message creation. Pass the model you will actually call, because counts differ between models.

**Document blocks.** A user message's content can be a list of blocks. A block of type `document` holds a document, and the API takes care of presenting it to the model. For plain text:

```python
def text_document(text: str, title: str) -> dict:
    return {
        "type": "document",
        "source": {"type": "text", "media_type": "text/plain", "data": text},
        "title": title,
    }
```

This replaces the `<contract title=...>` wrapper in `render`. `title` is optional, as is a `context` field for other metadata. The document block goes before the question in the content list, which is the documents-first ordering:

```python
question = "How much notice must Brightwater give to terminate the agreement for convenience?"
ask = {"type": "text", "text": f"{QUOTE_FIRST}\n\nQuestion: {question}"}

whole = [{"role": "user", "content": [text_document(load_text(), TITLE), ask]}]
chosen = select_clauses(load_clauses(), question, k=3)
small = [{"role": "user", "content": [text_document(render(chosen), TITLE), ask]}]
print("whole contract:", count(whole), "input tokens")
print("3 clauses:     ", count(small), "input tokens")

response = client.messages.create(model=MODEL, max_tokens=2000, system=SYSTEM, messages=small)
for block in response.content:
    if block.type == "text":
        print(block.text)
print("billed input tokens:", response.usage.input_tokens)
```

Selection, the quote-first instruction and the abstain rule are unchanged. The API does not choose which clauses to send.

**PDFs.** Contracts usually arrive as PDFs. A document block can carry one directly:

```python
def pdf_document(path: str) -> dict:
    with open(path, "rb") as f:
        data = base64.standard_b64encode(f.read()).decode("utf-8")
    return {"type": "document", "source": {"type": "base64", "media_type": "application/pdf", "data": data}}
```

The PDF documentation describes what happens: each page is converted to an image and its text is extracted, and the model receives both, so it can read tables, signatures and scanned pages as well as text. That has a token cost. On the date checked, the page gave 1,500 to 3,000 text tokens per page as typical, plus up to 1,568 tokens for each page image, and a limit of 600 pages per request (100 for models with a context window under one million tokens). A PDF can also be passed by URL, or uploaded once through the Files API and referenced by id; the token counting endpoint accepts only the base64 form.

For Lexa, that suggests a split. Send the PDF itself when layout carries meaning, such as a scanned signature page or a pricing table. For clause-level questions, extract the text once, split it into clauses, and send selected clauses as text: it is cheaper, and you control what the model sees. Chapter 11 returns to documents as images.

Other providers offer token counting and file inputs of their own; I did not check their current documentation for this chapter, so compare the details before you rely on them. A document block also accepts a setting that makes the model return citations tied to exact passages, which chapter 10 uses.

## Common mistakes

- **Sending everything because it fits.** A window of a million tokens is a limit. You pay for every token on every call, and irrelevant text gives the model more ways to be wrong.
- **Putting the question before a long document.** Put documents first and the question last, for quality and for caching.
- **Selecting without an abstain rule.** When the selector misses, a model with no permitted way to say so will answer from whatever it was given.
- **Blaming the prompt for a selection miss.** When a selected-context answer is wrong, first check whether the right passage was in the request.
- **Stripping the labels.** Passages without their document title and clause number cannot be cited, and passages from different documents get mixed up.
- **Summarising what must be quoted.** A summary is fine for orientation. An answer that will be checked against the source needs the source text.
- **Counting tokens with the wrong tool.** Character estimates and another provider's tokenizer both give wrong numbers. Use the provider's counting endpoint for the model you call, and count the whole request.
- **Forgetting the output.** Reserve room for the answer and any reasoning. An input that fills the window produces a truncated reply.
- **Tuning on the test questions.** A selector setting chosen to pass 12 questions will pass those 12. Keep some questions aside, and keep a fallback.
- **Putting variable text at the top.** A timestamp or a user name in the first line makes every request unique from the first token, and nothing after it can be cached.
- **Changing the context without measuring.** Each lever here helped some questions and hurt others. Only a fixed test set shows which.

## Summary

The context window holds everything the model knows about your task, and it is a budget shared by instructions, examples, documents, history, tool results and the output. Count requests before sending them, with the provider's endpoint when the number matters. A request that fits can still be answered badly: models use the start and end of a long context more reliably than the middle, and reliability falls as input grows. When you send a long document, put it first with the question last, and ask the model to quote the relevant passages before answering. Better still, select only the relevant parts, label them with their source, and compress only what the answer will not be checked against. Selection trades one failure for another, a missed passage in place of a missed detail, so give the model a way to say the answer is not there, and fall back to the long context when it does. Keep stable content at the top so that it can be cached. Measure every change on a fixed set of questions, and look at which questions moved.

## Terms introduced

- **context engineering**: deciding what goes into the model's context window for each request, in what form and in what order.
- **context budget**: an explicit allocation of the context window among instructions, examples, documents, history, tool results and the output, with a check that the total fits.
- **token counting**: finding out how many tokens a request will use before sending it, by estimate or with the provider's counting endpoint.
- **context rot**: the decline in a model's reliability as the amount of input grows, even when the task stays the same.
- **lost in the middle**: the tendency of a model to use information at the start and end of a long context more reliably than information in the middle.
- **context selection**: choosing, for each request, the subset of the available material that the request needs.
- **context compression**: replacing material with a shorter version, such as a summary or extracted quotes, at the cost of detail.
- **RAG**: retrieval-augmented generation, the pattern of retrieving passages relevant to a question from a larger collection and putting them in the prompt for the model to answer from.
- **long-context prompting**: laying out a prompt that contains tens of thousands of tokens of material so that the model can find and use what it needs.

## Interview questions

**1. The model supports a million tokens. Why not put the whole document in every request?**

Sometimes that is right, but there are three costs. You pay for every input token on every call and wait for it to be processed. Reliability tends to fall as input grows, and a model is more likely to miss something in the middle of a long context or to answer from a passage that only resembles the right one. And a full window leaves no room for history, tool results or the output. I would send the whole document when the question needs all of it, or when many questions hit the same document and caching makes it cheap. Otherwise I would select.

**2. What is "lost in the middle" and how do you design around it?**

It is the finding that models use the beginning and end of a long context more reliably than the middle; Liu and colleagues measured it in 2023 in multi-document question answering. Newer models show it less, but I treat it as a risk to test for. The design responses are to shorten the context by selecting, to put the most relevant material at the start or end, to put the question after the documents, and to ask the model to quote the relevant passages before answering.

**3. How should a prompt with a long document be laid out?**

Stable instructions in the system prompt, then the documents, each labelled with its source, then the task instructions and the question at the end. The question sits next to where the model starts answering, and everything before it is identical across requests, so it can be cached. For multiple documents I wrap each in tags with a title and other metadata, so that the model can cite them and does not mix them up.

**4. Your selected-context system gave a wrong answer. How do you debug it?**

I look at the exact request that was sent. If the passage with the answer is not in it, it is a selection failure and I work on the selector: chunking, the scoring method, the number of passages. If the passage is there and the answer is still wrong, it is a reading failure and I work on the prompt: labels, ordering, quote-first, fewer distracting passages. I also check that the prompt allows the model to say the answer is not in the context, because without that every selection miss turns into a confident wrong answer.

**5. When would you compress context, and what is the risk?**

When material is needed for orientation and not for exact wording: older conversation turns, background, an outline of a long document. The risk is that the compression drops the detail a later question needs, and a model-written summary can also introduce errors. For anything the answer is checked against, such as a contract clause or a figure in a filing, I keep the original text and compress around it.

**6. Explain RAG to someone who has not used it.**

The model only knows what is in the request, and you cannot send it everything. So you search your documents for the passages most relevant to the question, put those in the prompt, and ask the model to answer from them. It has a retrieval half, which is a search problem usually solved with embeddings and keyword search, and a generation half, which is prompt and context design. Its typical failure is retrieving the wrong passages, so it needs evaluation of the retrieval step on its own.

**7. How do you count tokens, and where in the system do you do it?**

For rough comparisons, a character-based estimate is fine. For anything that matters I call the provider's token counting endpoint with the full request and the model I will use, because counts differ by tokenizer and include instructions and tool definitions. I count where the request is assembled, compare the result against a budget that reserves room for the output, and handle an over-budget request in code by trimming history or selecting less.

**8. How do you decide whether a context change was an improvement?**

With a fixed set of questions and expected answers, run before and after. I look at correct, wrong and abstained counts, at input and output tokens and cost per question, and at which individual questions changed, because a change often fixes some and breaks others. I keep some questions out of tuning so that I am not just fitting settings to the test set. Latency I measure on the live system.

## Exercises

Solutions are in `code/ch06/solutions/`.

1. **Sweep the number of clauses.** Run the selected design with k from 1 to 6 and print correct, abstained and wrong counts, input tokens and cost for each. Find the smallest k that answers all 12 questions, and say why you should not simply ship that value. Solution: `ex1_sweep_k.py`.

2. **Remove the way out.** Take the question that selection misses (q10) and run it with and without the abstain instruction. Compare the two answers with the contract. Solution: `ex2_no_abstain.py`.

3. **Select to a token budget.** Replace the fixed k with a token budget: add clauses in order of relevance until the next one would not fit. Run budgets of 400, 800, 1,200 and 1,600 tokens and report the average number of clauses, the score and the input tokens. Solution: `ex3_pack_to_budget.py`.

4. **Move the clause.** For the termination question, rebuild the whole contract with clause 13 placed at every possible position, question last, and record where the scripted reader answers correctly. Then set `AIBOOK_LIVE=1` and see whether a real model shows any pattern on a contract this short. Solution: `ex4_position.py` (the live run is yours to do).
