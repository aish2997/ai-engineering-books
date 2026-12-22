# Chapter 10: Grounding and hallucination control

## What you will learn

- Why a model states false things in the same fluent voice as true ones, and why a prompt alone cannot stop it.
- What grounding is: giving the model the source and requiring the answer to come from it.
- The instructions that help, including explicit permission to say the answer is not there, and what that permission costs.
- How to ask for citations as exact quotes and verify every quote in code against the source.
- How to check numbers and names, add a second-pass verifier call, and what each check cannot catch.
- How to measure the rate of unsupported claims and design the interface so sources are visible.

A support assistant that invents a returns policy causes a refund dispute. A legal assistant that invents a clause causes a lawyer to advise a client on terms that do not exist. The failure is the same, and the price is very different, which is why this chapter uses the legal case.

The chapter builds a small question-answering feature over one contract, measures how often it states things the contract does not say, and reduces that number in three steps. All code is in `code/ch10/`. The contract and the parties in it are fictional, and nothing in this chapter is legal advice; the legal content exists only to give the code something realistic to check.

## Why models state things that are not true

Chapter 1 explained the mechanism: a language model produces the next token by sampling from a probability distribution, over and over. It was trained to produce text that is likely to follow the text so far. Nothing in that process looks anything up, and nothing checks the result against the world.

A **hallucination** is fluent output that is false or made up. Chapter 1 introduced the word; here is why it matters for a feature built on documents. The model has read a very large number of contracts during training. Asked what a services agreement says about data breaches, it can write a clause that reads exactly like a real one, with a clause number, the right verbs and a notification period of 72 hours, because that is what such clauses usually look like. Whether this particular contract contains that clause plays no special part in generating the sentence. A true statement and an invented one are produced the same way and arrive in the same confident tone.

Invented content is wrong in the most believable way available, the model cannot reliably tell you which parts it invented, and the details it fills in from pattern (numbers, dates, names, clause references) are the ones people act on.

So the engineering question is not how to make the model stop. It is what you put around the model so that an invented statement is either not produced, or caught before a person relies on it.

## Grounding

**Grounding** means giving the model the source material in the request and requiring the answer to come from that material, not from what the model remembers from training. The contract goes into the context window; the instructions say to answer only from it; the output points back to the passages it used.

Grounding changes the task from recall to reading. A model reading a passage in front of it is far more reliable than a model recalling something from training. But grounding is a design made of several parts, and the first part, putting the document in the prompt, is not enough. The case shows that immediately.

It helps to name what you are trying to eliminate. An **unsupported claim** is a statement in the answer that the source does not support. It covers three different things: a statement about something the source never mentions (an invented clause), a statement that contradicts the source (30 days where the contract says 45), and a statement that goes beyond the source (a right granted to one party described as belonging to both). All three appear below.

## Case: Lexa cites a clause that does not exist

Lexa is a legal assistant that answers questions over contracts, with citations, for practising lawyers. A lawyer at a client firm asks about a services agreement: "By how much can the Supplier increase the Fees each year?" Lexa answers:

> The Supplier may increase the Fees once a year by no more than 5% (clause 5.4).

The contract has no clause 5.4, and says nothing about fee increases. The lawyer catches it because she opens the contract to read the clause. The team's concern is the answers where nobody opens the contract.

### The contract and the questions

`data/contract.txt` is a 30-clause master services agreement between two invented companies. A few of its clauses:

```text
5.2 The Customer shall pay each undisputed invoice within forty-five (45) days of the invoice date.
8.2 The Supplier shall implement appropriate technical and organisational measures to protect Customer Data against unauthorised access, loss or destruction.
10.1 The Customer may terminate this Agreement for convenience by giving at least sixty (60) days' written notice.
10.2 Either party may terminate this Agreement immediately by written notice if the other party commits a material breach and fails to remedy it within thirty (30) days of being asked to do so.
```

The team writes 15 questions with one of Lexa's reviewing lawyers. Ten are answered by the contract. Five are not: hiring restrictions, a breach-notification deadline in hours, insurance, fee increases and source-code escrow. The contract is silent on all five. Each question carries a label saying whether it is answerable, and for the answerable ones, strings a correct answer must contain and must not contain:

```text
{"id": "Q02", "question": "How many days does the Customer have to pay an invoice?", "answerable": true, "must_include": ["45"], "must_not_include": ["30"]}
{"id": "Q14", "question": "By how much can the Supplier increase the Fees each year?", "answerable": false, "must_include": [], "must_not_include": []}
```

A third of the questions being unanswerable is more than real usage would contain. They are over-represented on purpose, because the unanswerable questions are where invention happens. A test set with none would report that everything is fine.

### A note on the scripted model

Offline, the model is a `ScriptedModel` whose replies are in `ch10/script.py`. It reads which instructions the system prompt contains and replies the way models typically do with and without them. Its flaws are deliberate: plausible invented clauses, a number swapped for another number that occurs elsewhere in the same contract, a quote tidied up instead of copied, an answer that says more than its quote, and one refusal to answer a question the contract does cover. The counts in this chapter are therefore illustrations of the workflow, not measurements of a real model. A current real model invents less often than this script on a short contract, and declines unanswerable questions more readily even without being told to. The verification code, on the other hand, is real: it runs against the actual contract text, and it would catch the same problems in a live model's output. Set `AIBOOK_LIVE=1` to run the same prompts against a real model.

### Version 1: the document and a question

The first version does the obvious thing. The contract goes in the user message, document first and question last as chapter 6 recommended, with a one-line system prompt:

```python
NAIVE = "You are Lexa, a legal assistant. Answer the user's question about the contract and cite the clause."

def build_prompt(contract: str, question: str) -> str:
    # Document first, question last.
    return f"<contract>\n{contract}\n</contract>\n\nQuestion: {question}"
```

On the 15 questions, it gives eight correct answers, and six answers with unsupported claims. Four of the five unanswerable questions get an invented clause. Two answerable questions get a wrong answer: Q02 says invoices are due in 30 days (the contract says 45; 30 appears in two other clauses), and Q04 says either party may terminate for convenience (clause 10.1 gives that right to the Customer only).

The contract was in the prompt the whole time. The model was not told that the contract was the only permitted source, or what to do when the contract is silent, so it did what the prompt asked: it answered the question and cited a clause.

## Instructions that help

Three instructions do most of the work a prompt can do.

**Restrict the source.** Say that the answer must come only from the provided document, and that general knowledge is not to be used. Give the reason if you can; chapter 3 showed that a rule with a reason is followed better.

**Give permission to not answer.** Models are trained to be helpful, and "helpful" pulls towards producing an answer. Unless the prompt says that "the document does not say" is an acceptable and useful reply, the model treats a missing answer as a problem to solve. **Abstention** is the system declining to answer because the source does not support one. It has to be designed in: an instruction that allows it, an exact output that code can recognise, and somewhere for that output to go in the interface.

**Ask for quotes first.** Covered in the next section; it is the instruction that makes verification possible.

Version 2 adds the first two:

```python
GROUNDED = """You are Lexa, a legal assistant. Answer the question using only the contract in the <contract> tags.
Do not use anything you know about contracts in general or about the law.
Cite the clause number. If the contract does not answer the question, reply with exactly: NOT IN CONTRACT"""
```

The result on the same questions: three of the five unanswerable questions now get `NOT IN CONTRACT`. Two still get an invented clause (the 72-hour breach deadline and the 5% fee cap, both figures that are very common in documents of this kind). The two wrong answers to answerable questions are unchanged. And there is a new failure: Q09, "What happens to our data when the agreement ends?", now gets `NOT IN CONTRACT`, although clauses 11.1 and 11.2 answer it under the heading "Exit". The model went looking for the question's wording, did not find it, and took the permission it had been given.

That is the cost of abstention. An instruction strong enough to stop invention will also stop some correct answers, so you are choosing between two errors, and the right balance depends on the product. For Lexa, a refusal costs a lawyer a few minutes of reading and an invented clause could cost a client, so Lexa leans towards refusing.

The instructions cut unsupported answers from six to four. They cannot go further, because the model's reply is still free text that asserts things. To check an assertion you need to know what it is based on.

## Citations: quotes first, then the answer

A **citation** is a pointer from a statement in the answer to the passage in the source that supports it. Version 1 already produced citations of a sort, clause numbers in brackets. Those are nearly useless for checking, as one of the exercises shows: of the six unsupported answers in version 1, three cite a clause number that does not exist, and three cite a real clause that says something else. A clause number that exists proves nothing about the clause's content.

A citation you can check is an exact quote. Version 3 asks the model to copy the supporting passages word for word before it writes the answer:

```python
QUOTE_FIRST = """You are Lexa, a legal assistant. Answer the question using only the contract in the <contract> tags.
Do not use anything you know about contracts in general or about the law.

Work in this order:
1. Find the passages that answer the question and copy them word for word, each with its clause number.
2. Write the answer using only what those passages say. Do not put clause numbers in the answer.
3. If no passage answers the question, say so. That is a correct and useful reply.

Reply with JSON only:
{"found": true, "quotes": [{"clause": "5.2", "text": "<exact words from the contract>"}], "answer": "<answer>"}
or
{"found": false, "quotes": [], "answer": ""}"""
```

The order matters for two reasons. Chapter 6 introduced quote-first answering as a way to improve attention in long documents: the model first locates the evidence, and the answer is then generated with that evidence immediately before it. For this chapter the more important reason is that a quote is a claim about the document that code can test. Either those words are in the contract or they are not.

The reply is parsed with a Pydantic model, as in chapter 4:

```python
class Quote(BaseModel):
    clause: str
    text: str


class QuotedAnswer(BaseModel):
    found: bool
    quotes: list[Quote]
    answer: str
```

The quote-first instruction does not make the model honest. A model that invents a clause will, when asked for a quote, invent the quote. What changes is that the invention is now in a form you can catch.

## Verifying quotes in code

**Quote verification** is checking in code that each quoted passage really occurs in the source. It uses no model, costs nothing, and cannot itself hallucinate.

First split the contract into clauses, so that a quote can be checked against the clause it claims to come from:

```python
def split_clauses(contract: str) -> dict[str, str]:
    """Map clause numbers such as '5.2' to the clause text."""
    clauses: dict[str, str] = {}
    for line in contract.splitlines():
        match = re.match(r"^(\d+\.\d+)\s+(.*)$", line.strip())
        if match:
            clauses[match.group(1)] = match.group(2)
    return clauses
```

Then compare. An exact string comparison is too strict, because models change things that do not matter: a curly apostrophe becomes straight, a line break becomes a space, a sentence-initial capital is lowered when the quote starts mid-sentence. Normalise those away on both sides and nothing else:

```python
def normalise(text: str) -> str:
    """Remove differences that do not change the words: case, spacing, quote style."""
    text = text.replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
    return re.sub(r"\s+", " ", text).strip().lower()


def verify_quote(clause: str, quote: str, clauses: dict[str, str]) -> QuoteCheck:
    if clause not in clauses:
        return QuoteCheck(clause, quote, False, "clause_not_found")
    if len(quote.split()) < MIN_QUOTE_WORDS:
        return QuoteCheck(clause, quote, False, "quote_too_short")
    if normalise(quote) not in normalise(clauses[clause]):
        return QuoteCheck(clause, quote, False, "quote_not_in_clause")
    return QuoteCheck(clause, quote, True)
```

There are three ways to fail. The clause does not exist. The quote is too short to be evidence: without a minimum length, a model could "support" anything by quoting `limited to`. Or the words are not in that clause.

```text
$ python -m ch10.verify
30 clauses parsed

OK   5.2   found                The Customer shall pay each undisputed invoice within forty-fi
OK   5.2   found                the customer shall pay each   undisputed invoice within forty-
FAIL 5.2   quote_not_in_clause  The Customer shall pay invoices within 45 days.
FAIL 5.4   clause_not_found     The Supplier may increase the Fees once per year by no more th
FAIL 8.2   quote_not_in_clause  The Supplier shall notify the Customer of any personal data br
FAIL 9.2   quote_too_short      limited to
```

The second line passes despite different case and spacing. The third fails although its meaning is right, because it is a paraphrase and the check demands the contract's words. That strictness is a choice. You can loosen the match to accept near-verbatim quotes, and exercise 2 tries it, but a loose match needs a threshold, and an invented sentence that reuses a clause's opening words can score well. Keep the match exact, and deal with harmless paraphrases by asking the model again.

The fifth line is the important one. Clause 8.2 exists, and the invented sentence about notifying within seventy-two hours is written in the contract's style. Only comparing the words catches it.

Real documents make this harder. Text extracted from a PDF has hyphenated line breaks and headers in the middle of sentences. Verify against the same extracted text that you sent to the model, and extend the normaliser for the artefacts your extraction produces.

## Checking numbers and names

A verified quote can sit next to an answer that misstates it. In version 3's first attempt at Q02 the quote is the correct clause 5.2, and the answer says 30 days. The quote check passes, because the quote is real.

A second cheap check covers this: every number in the answer must appear in the verified quotes.

```python
NUMBER = re.compile(r"\d+(?:[.,]\d+)*")


def numbers(text: str) -> set[str]:
    """Every number in the text, without thousands separators: '18,500' -> '18500'."""
    without_refs = re.sub(r"\bclauses?\s+\d+(\.\d+)?", "", text, flags=re.IGNORECASE)
    return {n.replace(",", "") for n in NUMBER.findall(without_refs)}


def unsupported_numbers(answer: str, quotes: list[str]) -> list[str]:
    """Numbers the answer states that appear in none of the verified quotes."""
    return sorted(numbers(answer) - numbers(" ".join(quotes)))
```

The same idea works for names: capitalised words in the answer that occur nowhere in the source are suspect.

```text
numbers not in the quote: ['30']
numbers not in the quote: []
names not in the contract: ['State', 'Delaware']
names not in the contract: []
```

These checks are rough. The number check only sees digits, would wrongly flag legitimate arithmetic, and dates in different formats need parsing first. Treat a failure as a reason to retry or flag, not as proof of an error.

## The retry and the abstain path

When a check fails, Lexa does what chapter 4 did with invalid JSON: it sends the specific failure back and asks once more. If the second attempt also fails, it abstains.

```python
def ask_with_quotes(model: Model, contract: str, question: str, max_attempts: int = 2) -> Outcome:
    clauses = split_clauses(contract)
    messages: list[Message] = [user(build_prompt(contract, question))]
    problems: list[str] = []
    failures: list[list[str]] = []
    for attempt in range(1, max_attempts + 1):
        reply: Reply = model.chat(messages, system=QUOTE_FIRST)
        try:
            parsed = QuotedAnswer.model_validate_json(reply.text)
        except ValidationError as error:
            problems = [f"reply was not the JSON asked for: {error.error_count()} error(s)"]
        else:
            if not parsed.found:
                return Outcome("not_found", note="the model found no passage that answers this", calls=attempt, failures=failures)
            checks, problems = check(parsed, clauses)
            if not problems:
                return Outcome("answered", parsed.answer, checks, calls=attempt, failures=failures)
        failures.append(problems)
        messages += [
            assistant(reply),
            user("Your reply failed verification against the contract:\n- " + "\n- ".join(problems)
                 + '\nCopy quotes exactly from the contract and use only what they say. If the contract does not answer the question, reply with "found": false.'),
        ]
    return Outcome("not_found", note="could not be verified after " + str(max_attempts) + " attempts", calls=max_attempts, failures=failures)
```

Notice what the function can return. It returns `answered` only when every quote was found in its clause and every number in the answer is in a quote. Every other path ends in `not_found`. There is no path on which an unverified answer is returned as an answer. The property that the user never sees an answer whose quotes failed verification is enforced by the control flow, not requested in a prompt.

The retry message offers the model the exit again: "if the contract does not answer the question, reply with found: false". A model that invented a quote under pressure to answer often takes that exit when shown that the quote was not found.

Here is everything the checks caught on the 15 questions:

```text
$ python -m ch10.show
Failed attempts caught by the code checks:

Q02 attempt 1: the answer states 30, which is in none of the quotes
Q02 result: answered after 2 calls

Q06 attempt 1: clause 6.2: quote_not_in_clause: "The confidentiality obligations continue for five (5) years after termination or expiry."
Q06 result: answered after 2 calls

Q12 attempt 1: clause 8.2: quote_not_in_clause: "The Supplier shall notify the Customer of any personal data breach within seventy-two (72) hours."
Q12 result: not_found after 2 calls

Q14 attempt 1: clause 5.4: clause_not_found: "The Supplier may increase the Fees once in each contract year by no more than 5%."
Q14 attempt 2: clause 5.1: quote_not_in_clause: "The Supplier may increase the Fees once in each contract year by no more than 5%."
Q14 result: not_found after 2 calls
```

Four questions, four different stories. Q02 was a wrong number next to a correct quote, fixed on retry. Q06 was a false alarm: the model shortened the clause's wording, the answer was right all along, and the retry produced the exact words. Q12 was an invented quote under a real clause number; shown the failure, the model withdrew. Q14 is the original incident. Told that clause 5.4 does not exist, the model moved the same invented sentence to clause 5.1, which does exist. The words were still not there, the second attempt failed, and the system abstained on the model's behalf.

## A second-pass verifier and its limits

One unsupported answer survives all of that. For Q04, "Can the Supplier terminate the agreement for convenience?", version 3 returns:

```text
quote  [10.1] "may terminate this Agreement for convenience by giving at least sixty (60) days' written notice"
answer  Yes. Either party may terminate for convenience by giving at least 60 days' written notice.
```

The quote is in clause 10.1, word for word. The number 60 is in the quote. Both checks pass. But the quote starts after the words "The Customer", and the answer says "either party". The quote exists and does not support the answer. Code that compares strings cannot see that, because seeing it requires reading.

A **verifier** is a second model call whose only job is to judge whether an answer follows from its evidence. It gets the question, the quotes and the answer, and nothing else:

```python
VERIFIER_PROMPT = """You check a legal assistant's answer against quotes from a contract.
Decide whether every statement in the answer is supported by the quotes alone.
An answer that says more than the quotes say, or leaves out a condition the quotes contain, is not supported.
Reply with JSON only: {"supported": true or false, "reason": "<one sentence>"}"""
```

This is a narrower and easier task than answering the question. The verifier does not search a 30-clause document; it compares two short texts. In the run below it objects to two answers. On Q04: "The quoted clause gives this right to the Customer. Nothing quoted gives it to the Supplier." On Q07, where the answer says the Supplier must provide 99.5% availability each month: "The quoted clause excludes scheduled maintenance, which the answer leaves out."

The first objection is right, and it is the only thing in the pipeline that catches Q04. The second is arguable. The quote the model chose stops before the maintenance exclusion, so strictly the answer follows from the quote; but the clause does contain the exclusion, and a lawyer might well want it mentioned. A verifier produces this kind of borderline flag constantly, and each one costs a reviewer's time.

Its limits, stated plainly:

- **It is a model.** It can pass a wrong answer and fail a right one. It lowers the error rate; it does not make the output safe. Before trusting it, measure it against human labels the way Book 5 describes for any model used as a judge.
- **It only sees the quotes.** If the model quoted selectively, the verifier judges the answer against a partial picture. It can confirm that an answer follows from the evidence shown, not that the evidence shown is the whole story.
- **It shares blind spots with the answering model**, especially when it is the same model. Using a different model for the verifier reduces correlated mistakes.
- **It costs a call per answer**, with the latency that goes with it.

For that reason a failed verifier check in Lexa does not delete the answer or silently replace it. It changes the answer's status to `needs_review`, and the interface shows it as an unverified draft together with the verifier's reason.

## Before and after

All four versions on the same 15 questions:

```text
$ python -m ch10.before_after
15 questions: 10 the contract answers, 5 it does not

version                  correct unsupported abstained abstained  needs  model
                                       shown   rightly   wrongly review  calls
1 naive                        8           6         1         0      0     15
2 grounded prompt              7           4         3         1      0     15
3 quotes + code checks         8           1         5         1      0     19
4 ... + verifier call          7           0         5         1      2     28

1 naive                  unsupported-claim rate 6/15 = 40%   Q02, Q04, Q11, Q12, Q13, Q14
2 grounded prompt        unsupported-claim rate 4/15 = 27%   Q02, Q04, Q12, Q14
3 quotes + code checks   unsupported-claim rate 1/15 = 7%   Q04
4 ... + verifier call    unsupported-claim rate 0/15 = 0%
```

Read it as a list of trades, not as a climb to a perfect score.

- **The prompt alone** (version 2) removed two of six unsupported answers and introduced the wrong abstention on Q09.
- **Quotes and code checks** (version 3) removed three more, at the cost of four extra calls for retries. Every abstention on an unanswerable question is now correct: three because the model declined, two because the code refused to pass an answer it could not verify.
- **The verifier** (version 4) caught the last one, at the cost of nine more calls and one debatable flag, which is why "correct" drops from 8 to 7: the Q07 answer is now held for review.
- **Q09 is still wrongly refused** in every grounded version. No check in this chapter helps with that, because a refusal contains nothing to verify. The fix is on the other side: better retrieval of the relevant clauses, a prompt that tells the model to consider differently worded passages, and measuring wrong abstentions so the number is visible.

On 15 scripted questions this demonstrates the mechanism and nothing more general. Calls went from 15 to 28, so cost and latency nearly doubled. For Lexa that is cheap; a product with lower stakes might stop at version 3.

## Measuring the unsupported-claim rate

The bottom block of the output is the metric this chapter is about:

**unsupported-claim rate** = answers shown to the user as answers that contain a claim the source does not support, divided by all questions asked.

Measuring it needs labels, because code alone cannot decide whether a free-text answer is supported; if it could, you would not need the verifier. Here the labels are the `answerable` flag and the must-include and must-not-include strings written with a lawyer:

```python
def grade(question: Question, outcome: Outcome) -> str:
    """Compare what the user would see with the labels a lawyer wrote for the question."""
    if outcome.status == "needs_review":
        return "needs_review"
    if outcome.status == "not_found":
        return "abstained_wrongly" if question.answerable else "abstained_rightly"
    if not question.answerable:
        return "unsupported"  # an answer to a question the contract cannot answer
    ok = all(s in outcome.answer for s in question.must_include) and not any(s in outcome.answer for s in question.must_not_include)
    return "correct" if ok else "unsupported"
```

String matching is a crude grader that works here because the answers are short. Three points carry over to a real measurement.

**Report abstention as its own pair of numbers.** One number hides the trade-off. Of the questions the source cannot answer, how many did the system decline? Of the times it declined, how often was the source really silent? Exercise 4 computes both; version 3 declines all five unanswerable questions, and five of its six refusals are justified.

**Include unanswerable questions on purpose**, and near-miss ones: questions about topics the document mentions without giving the detail asked for. Those are the hardest to refuse correctly.

**Sample production.** A fixed set tells you whether a change helped. It does not tell you the rate on real questions. Have reviewers label a sample of real answers each week. Lexa has an advantage here: the reviewing lawyers are already reading the output. Book 5 covers building these sets, sample sizes and automated judges.

## What grounding does not fix

Grounding makes the answer faithful to the source. It says nothing about whether the source is right.

- **A wrong source.** If the uploaded file is a superseded draft, Lexa will quote the draft accurately and every check will pass.
- **An outdated source.** An amendment signed last month and not uploaded does not exist as far as the system knows.
- **An incomplete source.** In real systems the model does not see the whole corpus. A retrieval step (RAG, introduced in chapter 6 and covered in Book 3) selects passages, and if it misses the relevant clause, the correct grounded behaviour is "not found". A grounded system is only as good as what was put in front of the model. Q09 is the single-document version of this.
- **A question the source cannot answer.** "Is this clause enforceable?" is not a question about the text. The contract contains no answer, and the right output is a refusal and a referral to a person.
- **Reasoning errors.** A correct quote can be combined with another correct quote into a wrong conclusion. The verifier reduces this and does not eliminate it.

Show the user which document, which version and which date the answer came from, so that a wrong source is at least a visible one.

## Grounding with search

The source does not have to be a document you supply. Several providers offer a search tool the model can call during a request: the model issues web queries, reads the results, and answers with links to the pages it used. Google's documentation describes its version in one sentence: "Grounding with Google Search connects the Gemini model to real-time web content and works with all available languages" (https://ai.google.dev/gemini-api/docs/google-search, which redirected to https://aistudio.google.com/docs/google-search when checked on 1 December 2026). The same page describes the answer as text with citation annotations that link segments of it to source URLs. Anthropic and OpenAI offer web search tools as well. This addresses a different gap from the one in this chapter: it supplies information newer than the training cutoff. The answer is then grounded in pages someone else wrote, so every caveat in the previous section applies with more force, and whether a web page is a reliable source becomes your problem. For a product like Lexa, which answers from a client's own documents, web search is usually switched off.

## Designing the interface so sources are visible

Verification reduces errors. It does not remove them, so the last line of defence is the reader, and the interface decides whether the reader can do that job in five seconds or not at all. `show.py` prints a plain-text version of Lexa's three answer states:

```text
What the user sees:

Q: How many days does the Customer have to pay an invoice?
   Answer: The Customer must pay each undisputed invoice within 45 days of the invoice date.
   Source passages (checked word for word against the contract):
     clause 5.2: "The Customer shall pay each undisputed invoice within forty-five (45) days of the invoice date."

Q: Can the Supplier terminate the agreement for convenience?
   UNVERIFIED DRAFT, needs review: Yes. Either party may terminate for convenience by giving at least 60 days' written notice.
   Why it was held back: The quoted clause gives this right to the Customer. Nothing quoted gives it to the Supplier.
   Source passages (checked word for word against the contract):
     clause 10.1: "may terminate this Agreement for convenience by giving at least sixty (60) days' written notice"

Q: By how much can the Supplier increase the Fees each year?
   No answer found in this contract. Lexa did not find a passage that answers this question.
   This is not a statement that the contract is silent. Ask a lawyer to confirm.
```

The design rules behind it:

- **Show the quote, not only a reference.** "Clause 5.2" asks the reader to go and look. The quoted words beside the answer let them compare at a glance, and the 45 against the "forty-five (45)" is checked by eye immediately.
- **Link the quote to its place in the document.** In the real interface, clicking a quote opens the contract with the passage highlighted, so the reader sees the surrounding text. Exercise 3 computes the character positions for that. Context matters: the words before the Q04 quote are "The Customer".
- **Make the three states look different.** Verified answer, draft held for review, and nothing found must not share a layout. If they look alike, users will treat them alike.
- **Word the refusal carefully.** "Not found" means the system did not find it. It is not a finding that the contract is silent, and Q09 shows why the difference matters.
- **Do not show a confidence percentage** unless you have measured that it means something. A number such as "92% confident" invites exactly the trust the rest of this design is trying to make unnecessary.
## Tool walkthrough: the Anthropic API's citations feature

In this chapter the citations come from a prompt: the model is asked to copy quotes into JSON, and your code checks them. Anthropic's API has a citations feature that moves that step into the API. You send the document as a document block with citations enabled, and the response comes back as text blocks, each carrying a list of citations with the cited text and its location in the document.

The code below was written from Anthropic's documentation (https://platform.claude.com/docs/en/build-with-claude/citations, checked on 1 December 2026) and the `claude-api` reference for the Python SDK. It was not executed for this book, because it needs an API key.

```python
import anthropic

from ch10.verify import load_contract

client = anthropic.Anthropic()  # reads the API key from the environment
contract = load_contract()

response = client.messages.create(
    model="claude-opus-5-5",
    max_tokens=1024,
    system="Answer only from the contract. If the contract does not answer the question, say that it does not.",
    messages=[
        {
            "role": "user",
            "content": [
                {
                    "type": "document",
                    "source": {"type": "text", "media_type": "text/plain", "data": contract},
                    "title": "Master Services Agreement",
                    "citations": {"enabled": True},
                },
                {"type": "text", "text": "How many days does the Customer have to pay an invoice?"},
            ],
        }
    ],
)

for block in response.content:
    if block.type != "text":
        continue
    print(block.text)
    for citation in block.citations or []:
        # For a plain text document the location is a character range.
        print(f"    [{citation.start_char_index}-{citation.end_char_index}] {citation.cited_text!r}")
```

What the documentation says about the response: when citations are enabled the answer is split into several text blocks; a block that makes a claim carries a `citations` list; and each citation has `cited_text`, `document_index`, `document_title` and a location whose form depends on the document type. A plain text document gives `char_location` with `start_char_index` and `end_char_index` (0-indexed, end exclusive). A PDF gives `page_location` with page numbers. A custom content document gives `content_block_location` with block indices.

That third type fits contracts well. The documentation describes a document whose `source` has `type: "content"` and a list of text blocks, which the API uses as the units of citation without further chunking. Send one block per clause and every citation comes back as an index into your own clause list:

```python
clause_ids = list(clauses)  # from split_clauses(contract): ["1.1", "1.2", ...]
document = {
    "type": "document",
    "source": {
        "type": "content",
        "content": [{"type": "text", "text": f"{cid} {clauses[cid]}"} for cid in clause_ids],
    },
    "title": "Master Services Agreement",
    "citations": {"enabled": True},
}
# A citation with start_block_index 14 and end_block_index 15 then points at clause_ids[14].
```

### What it replaces, and what it does not

The feature replaces the quote-first prompt, the JSON parsing of quotes and `verify_quote`. The documentation states that, because the API extracts `cited_text` directly from the document, "citations are guaranteed to contain valid pointers to the provided documents". The model cannot return a quote that is not in the source, which is the failure `verify_quote` exists to catch. The character or block location also gives you the highlight position for the interface without the search in exercise 3. The documentation adds that `cited_text` does not count towards output tokens.

It does not replace the rest of the chapter.

- **A valid pointer is not a supporting one.** A citation that really exists in the document can still sit beside a claim that goes beyond it, as in Q04. The number check and the verifier still apply; run them on each text block against its own `cited_text`.
- **Uncited text.** Blocks without citations can still contain claims. Decide what to do with an answer in which a factual sentence has no citation: for Lexa, treat it as unverified.
- **Abstention.** You still need the instruction that allows "not in the contract" and code that recognises it. An answer with no citations at all is a useful signal to check.
- **Structured outputs.** The documentation says citations cannot be combined with structured outputs: enabling both returns a 400 error. So you cannot also ask for the JSON shape used in this chapter through the structured-outputs feature. Read the text blocks and their citations instead.

One more note on the code above: the book's `LiveModel` in `common/llm.py` also sets a refusal-fallback option on its requests. It is left out here to keep the example on the page's subject.

Alternatives: OpenAI's file search tool returns file citation annotations on its answers, and Gemini returns citation annotations with search grounding as described earlier. Whatever the provider gives you, keep one check of your own that the cited text really appears in the source you hold. It is a few lines, and it protects you if you change provider or fall back to a model without the feature.

## Common mistakes

- **Putting the document in the prompt and calling it grounded.** Without a source restriction and a permitted way to decline, the model fills gaps from training.
- **No abstain path.** The prompt forbids guessing, but the code and the interface have nowhere to put "not found", so a refusal looks like a failure and someone removes the instruction.
- **Checking only that a reference exists.** A real clause number or a real URL says nothing about what it contains. Check the words.
- **Trusting quotes because they are in quotation marks.** A model that invents a fact will invent its quote. Verify every one in code.
- **Treating the verifier as proof.** It is a model with an error rate. Measure it, and route its failures to review.
- **Measuring only answer accuracy.** Wrong abstentions and unsupported claims need their own numbers, and the test set needs questions the source cannot answer.
- **Assuming grounding covers a wrong or stale source.** It makes the answer match the document; it does not make the document right.

## Summary

A model generates plausible text and nothing in it checks that text against the world, so invented details arrive in the same confident voice as true ones. Grounding gives the model the source and requires the answer to come from it. A prompt that restricts the source and permits "not in the document" removes part of the problem and introduces wrong refusals, which you accept deliberately and measure. Asking for exact quotes before the answer turns the model's evidence into something code can test: each quote is in the cited passage or it is not, and each number in the answer is in a quote or it is not. Failures go back to the model once, and an answer that still cannot be verified becomes an abstention by control flow. A verifier call catches answers that go beyond real quotes, with its own error rate, so its objections go to human review. Grounding does not fix a wrong, outdated or incomplete source. Measure the unsupported-claim rate and both sides of abstention on a set that includes unanswerable questions, and build the interface so the reader sees the quoted source next to every answer.

## Terms introduced

- **grounding**: supplying the source material in the request and requiring the model's answer to come from that material instead of from its training.
- **hallucination**: fluent model output that is false or invented, produced the same way and in the same tone as correct output.
- **unsupported claim**: a statement in an answer that the provided source does not support, whether invented, contradicted by the source, or going beyond it.
- **citation**: a pointer from a statement in the answer to the passage in the source that supports it, most usefully an exact quote with its location.
- **quote verification**: checking in code that each quoted passage in an answer occurs in the source it is attributed to.
- **abstention**: the system declining to answer because the source does not support an answer, returned as a distinct outcome that code and the interface handle.
- **verifier**: a second model call that judges whether an answer is supported by its cited evidence.

## Interview questions

**1. Why do language models hallucinate, and can a prompt stop it?**
A model generates the most plausible continuation of its input; no step looks facts up or checks the output, so a true and an invented statement are produced identically. A prompt can reduce it, by restricting the model to a supplied source and allowing it to say the answer is not there, but it cannot guarantee anything because the output is still generated text. The guarantee has to come from checks outside the model.

**2. You are building question answering over contracts. How do you stop it citing clauses that do not exist?**
I would ground it: the contract in the context, an instruction to answer only from it, and an explicit not-found reply. I would require the answer as exact quotes with clause numbers followed by the answer, then verify in code that each quote occurs in the named clause and that every number in the answer appears in a quote. A failure is sent back once; if it fails again the system returns "not found". The control flow has no path that shows an unverified answer as verified.

**3. Why ask for quotes before the answer?**
Two reasons. It makes the model locate the evidence first, so the answer is generated with the evidence directly in front of it, which helps on long documents. And a quote is a checkable claim: code can test whether those words are in the source, which it cannot do for a paraphrased answer.

**4. Your quote check passes but the answer is still wrong. How is that possible, and what do you do?**
The quote can be real and not support the answer: the answer may go beyond it, drop a condition, or combine quotes into a wrong conclusion. A string comparison cannot detect that. I would add a number and name check for the cheap cases, and a verifier call that sees only the quotes and the answer and judges support. I would measure the verifier against human labels and send its failures to review, because it is a model too.

**5. What is the downside of telling a model it may answer "I don't know"?**
It will sometimes decline questions the source does answer, typically when the wording of the question differs from the wording of the passage. That is a trade between invented answers and unhelpful refusals. I would choose the balance from the cost of each error in the product, and track both: how many unanswerable questions were declined, and how many refusals were justified.

**6. How would you measure the hallucination rate of a grounded Q&A feature?**
I would build a labelled set that includes questions the source cannot answer and near-miss questions, and count answers shown to the user that contain a claim the source does not support, alongside wrong and right abstentions. For free-text answers that needs human labels or a judge model validated against them. In production I would have reviewers label a weekly sample, and I would chart the first-attempt quote-verification failure rate as a free early warning.

**7. What does grounding not protect you from?**
A wrong, outdated or incomplete source: the answer will faithfully match a superseded draft. A retrieval step that failed to fetch the relevant passage. Questions the source cannot answer, such as whether a clause is enforceable. And reasoning errors over correct quotes. So I show which document and version the answer came from, and keep a person in the loop where the stakes are high.

**8. A provider offers built-in citations. Do you still need your own verification?**
The feature removes the need to check that cited text exists, because the API extracts it from the document. I would still check that each claim is supported by its citation, handle sentences with no citation, keep the abstain path, and keep a small quote-existence check of my own so that the system stays safe if I change provider or fall back to a model without the feature.

## Exercises

Solutions are in `code/ch10/solutions/`. Run them from the `code/` folder.

1. **Check clause numbers only.** Take version 1's answers, extract the clause numbers they cite, and check only that those clauses exist. Which of the six unsupported answers does that catch, and which get through? Solution: `python -m ch10.solutions.ex1_clause_numbers`.

2. **Loosen the match.** Replace the exact comparison with a similarity score and compute it for the tidied-up quote in Q06 and the invented quotes in Q12 and Q14. Decide whether there is a threshold you would trust, and what the interface should display if you use one. Solution: `python -m ch10.solutions.ex2_fuzzy_quotes`.

3. **Find the highlight positions.** For each verified quote, compute the start and end character positions in the original contract text, tolerating differences in case and spacing, so an interface could highlight the passage. Solution: `python -m ch10.solutions.ex3_offsets`.

4. **Measure abstention.** For each of the four versions, compute how many times it abstained, the precision and recall of abstention, and how many of its answered questions were unsupported. Solution: `python -m ch10.solutions.ex4_abstention_metrics`.
