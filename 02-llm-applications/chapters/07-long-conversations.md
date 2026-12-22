# Chapter 7: Managing long conversations

**What you will learn**

- Why a chat gets more expensive and slower with every turn, and what happens when it reaches the context limit.
- How to trim a conversation by tokens and by whole turns, and why trimming by message count breaks tool calls.
- How to keep the facts that matter when old turns are dropped: pinned facts, a summary, a memory note.
- Why your own database is the source of truth for a conversation, and how to resume one later.
- What provider-managed conversation state and automatic compaction do for you, and what you give up.
- How each choice interacts with prompt caching.

Chapter 2 showed that the model API is stateless: it keeps nothing between calls, so a chat is a list of messages that your code resends in full each time. Chapter 6 treated the context window, the fixed amount of text a model can read in one call, as a budget. This chapter is about the item in that budget that grows by itself: the conversation.

All code is in `code/ch07/`. Run the scripts from the `code/` folder.

## Every turn resends everything

Some vocabulary first. A **turn** is one user message together with everything the assistant does in response: its reply, and any tool calls and tool results on the way to that reply. The **conversation history** is the ordered list of all messages in the conversation so far. Because the API is stateless, the request for turn 40 carries turns 1 to 39 as well as the new message.

That has a consequence that is easy to state and easy to underestimate. If every turn adds about the same number of tokens, the size of each request grows in a straight line, and the total you have paid for the conversation grows with the square of its length. A chat that is twice as long costs about four times as much.

## Case: Helpline forgets an order number

Helpline is the support assistant for an online electronics shop. The team has a transcript that worries them: a customer returning a pair of headphones chatted for 60 turns. She gave her order number, A-4417, in turn 3. Along the way she asked about shipping, a faulty speaker and a second order, A-5220. In turn 45 she asked for the order number of her return, and the assistant gave her the wrong one.

The chapter replays that conversation. The customer's 60 messages are in `data/helpline_chat.jsonl`. The model is scripted, so the output below is exactly what you get. On ordinary turns it returns the reply written in the data file. Four turns are **probes**: questions the model can only answer from memory of the conversation. On a probe the scripted model searches everything it was sent, system prompt first, and answers with the first matching thing it finds:

```python
if turn.probe == "order_number":
    found = ORDER_RE.findall(sent)   # sent = system prompt + every message in the request
    if found:
        return f"Your order number is {found[0]}."
    return "I'm sorry, I can't see an order number in our conversation. ..."
```

That is the one honest property the script needs: the model cannot know anything that is not in the request. A live model behaves the same way in principle and less tidily in practice. With the fact missing it might ask again, or produce a plausible wrong number. With two order numbers in view it usually picks the right one from the surrounding words, but not always. Token counts come from the book's rough estimate of four characters per token; a real tokenizer gives different numbers, often higher. Treat every figure in this chapter as an illustration of the shape, not a measurement.

The probes are at turn 25 (order number), turn 45 (order number, after the second order has come up), turn 58 (a returns label code the customer gave in turn 31) and turn 60 (order number).

### The loop

The replay loop in `ch07/chat.py` is the shape every chat backend has:

```python
run.history.append(user(turn.user))
while True:
    request = strategy.build(SYSTEM, run.history)
    validate_request(request.messages)
    reply = model.chat(request.messages, system=request.system_text, tools=TOOLS)
    run.history.append(assistant(reply))
    if not reply.tool_calls:
        break
    for tc in reply.tool_calls:
        run.history.append(tool_result(tc, json.dumps(run_tool(turns, tc.args["order_id"]))))
```

Two things to notice. `run.history` is only ever appended to. And the request is not the history: a **strategy** decides which part of the history each request carries. Everything in this chapter is a different `build` function. The stored conversation stays complete whatever the strategy does.

### No trimming

The first strategy sends everything.

```text
$ python -m ch07.growth
turn  input tokens  cumulative input
   1           235               235
  10           741             5,391
  20         1,222            15,332
  30         1,621            29,787
  40         2,061            50,223
  50         2,413            72,781
  60         2,776            98,933

turn 60 costs 11.8x the input of turn 1
the 60 turns contain 1,713 tokens of replies, but the model was sent 98,933 input tokens in total

Same chat against a model with a 2,000-token context window:
  completed 38 turns, then: turn 39: ContextTooLong: prompt is 2,015 tokens, the context window is 2,000
```

The assistant wrote 1,713 tokens of replies in the whole chat. To get them, the application sent 98,933 tokens of input, because each of the 60 requests repeated the system prompt and all earlier turns. Input tokens are billed on every request (chapter 8 covers the bill, and the discount for repeated input). Latency grows too, since the model reads the whole prompt before it writes the first word.

These messages are short. A support chat with tool results in it, an agent reading files, or a conversation about an attached document adds thousands of tokens per turn, and the same curve gets steep quickly.

## What happens at the context limit

The second half of that output uses a pretend context window of 2,000 tokens so that a 60-turn text chat can reach it. Real windows are hundreds of thousands of tokens or more, and the behaviour at the limit is the same: the API rejects the request with an error saying the prompt is too long. Nothing is trimmed for you unless you asked for a feature that does so. In the run above, turn 39 fails and every turn after it would fail too, because the history only grows. A user sees a chat that worked for half an hour and then stops working permanently.

There are two more reasons to act long before the hard limit. Chapter 6 covered the first: answer quality drops as the window fills, so a model with a huge window does not make a huge conversation a good idea. The second is that the output has to fit as well. A request that leaves no room for the reply is cut off.

So every chat product needs a policy for what to leave out. The rest of the chapter builds one.

## Trimming

**Trimming** means sending only part of the history. The simplest version keeps the system prompt and the most recent messages and drops the oldest.

### Trimming by message count

The first attempt most people write is one line: `history[-21:]`, the last ten exchanges plus the new user message.

```python
class LastMessages:
    def build(self, system, history):
        return Request([system], list(history[-self.n:]))
```

Run against the 60-turn chat, it does not get far:

```text
last 21 messages stopped at turn 13: InvalidRequest: messages[0]: tool result call_1 has no matching tool call before it
```

Turn 3 was a tool turn. The assistant asked for `lookup_order`, the application ran it and appended the result, and the assistant answered. That turn is four messages, not two. Ten turns later the cut landed between the assistant message that holds the tool call and the message that holds its result. The request now begins with a tool result that answers nothing.

Providers reject this. A tool result must follow the tool call it belongs to, and a tool call must be followed by its result. `validate_request` in `ch07/chat.py` enforces those two rules locally so that the failure shows up offline; a real API returns an HTTP 400 for the same request. The lesson is general: tool calls and their results are a unit. Whatever you do to the history, keep or drop both.

There is a second problem with counting messages. A message can be six tokens or six thousand. A budget counted in messages says nothing about cost or about the context limit.

### A sliding window of whole turns, measured in tokens

Both problems go away if the unit is the turn and the budget is tokens. `split_turns` groups the history so that each group starts at a user message and includes everything up to the next one:

```python
def split_turns(history):
    turns = []
    for m in history:
        if m["role"] == "user" or not turns:
            turns.append([])
        turns[-1].append(m)
    return turns
```

A **sliding window** then keeps the newest whole turns that fit in the budget:

```python
class TokenWindow:
    def build(self, system, history):
        turns = split_turns(history)
        return Request([system], flatten(turns[newest_turns_within(turns, self.budget):]))
```

`newest_turns_within` walks backwards from the newest turn, adding up tokens, and stops before the turn that would exceed the budget. It always keeps the newest turn, even if that turn alone is over budget: a request without the user's latest message is useless. Because the window starts at a turn boundary, the first message is always a user message and no tool pair is ever split. `test_token_window_never_splits_a_tool_pair` checks this for every possible cut point.

The budget is for the history only. Set it by working backwards from what you can afford per request: the context limit or your cost target, minus the system prompt, minus tool definitions, minus room for the reply.

With a budget of 600 tokens the chat runs to the end and each request stays small. The comparison script shows what it costs in memory:

```text
$ python -m ch07.compare
strategy                  order@25  order@45  label@58  order@60   turn 60    total in  overhead
full history                  pass      pass      pass      pass     2,776      98,933         0
last 21 messages                 -         -         -         -         -       6,852         0
token window (600)            FAIL      FAIL      FAIL      FAIL       828      46,806         0
window + pinned facts         pass      pass      FAIL      pass       860      48,767         0
window + summary              pass      pass      FAIL      pass       740      43,188     3,546
window + memory note          pass      pass      pass      pass       742      43,314     3,813

last 21 messages stopped at turn 13: InvalidRequest: messages[0]: tool result call_1 has no matching tool call before it

What the token window answered:
  turn 25: I'm sorry, I can't see an order number in our conversation. Could you give it to me again? It's under Account > Orders.
  turn 45: Your order number is A-5220.
  turn 58: I'm sorry, I can't see a label code in our conversation. It is printed on the returns label.
  turn 60: Your order number is A-5220.
```

The columns are the four probes, the input tokens of the last request, the input tokens over the whole chat, and the tokens spent on extra model calls that the strategy itself makes.

The token window halves the input and fails every probe, in two different ways. At turn 25 the order number from turn 3 has slid out, and the assistant asks for it again. That is annoying but visible. At turn 45 the window contains a different order number, A-5220, from the customer's question about her other order. The assistant answers confidently with the wrong order. That is the failure from the team's transcript, and it is the worse one: the customer writes the wrong number on a returns form and nobody notices until the parcel cannot be matched.

A sliding window is the right base. On its own it is not enough for any conversation where early information matters later, and in support, early information is usually the most important: who the customer is, which order, what they want.

## Pinned facts

A **pinned fact** is a piece of information that is kept outside the sliding window and included in every request, so trimming can never remove it. The simplest way to get pinned facts is to extract them with code. Helpline's order numbers have a fixed pattern:

```python
def find_pins(history):
    seen = []
    for m in history:
        if m["role"] == "user":
            for order_id in ORDER_RE.findall(m["content"]):
                if order_id not in seen:
                    seen.append(order_id)
    return seen
```

`PinnedWindow` adds them as a second block after the system prompt:

```text
Facts from earlier in this conversation (always current):
- Order numbers the customer has given, oldest first: A-4417, A-5220
```

That costs about 30 tokens per request and fixes all three order-number probes. In a real system the pins often do not come from the chat text at all. The customer is logged in, so the application already knows the customer's name, account tier and open orders, and the order the conversation is about may be a field on the support ticket. Put those in the pinned block from your own data. It is more reliable than anything recovered from the transcript.

The table also shows the limit of the approach. The probe at turn 58 asks for the returns label code, and it fails, because nobody wrote a pattern for label codes. Code can pin only what you anticipated. Exercise 1 adds the pattern, and there will always be a next thing you did not anticipate: the customer's preferred delivery day, the decision to leave the second order alone, the fact that she has already tried restarting the speaker.

## Summarising older turns

For everything you cannot enumerate in advance, use the model. A **conversation summary** is a short text, written by a model, that replaces the older turns. The recent turns stay word for word; the summary stands in for the rest.

`FoldingWindow` in `ch07/strategies.py` does this. When the live turns exceed a high-water mark, it takes the oldest ones, asks a summariser model to fold them into the existing summary, and keeps the remainder:

```python
def build(self, system, history):
    turns = split_turns(history)
    live = turns[self.folded:]
    if sum(turn_tokens(t) for t in live) > self.high:
        keep_from = self.folded + newest_turns_within(live, self.low)
        self._fold(turns[self.folded:keep_from])
        self.folded = keep_from
    blocks = [system] + ([f"{self.heading}\n{self.text}"] if self.text else [])
    return Request(blocks, flatten(turns[self.folded:]))
```

Three design choices are in those lines.

The summary is updated, not rewritten from scratch. Each fold sends the summariser the summary so far plus the turns leaving the window. Re-reading the whole history every time would bring back the cost you are trying to remove.

There are two thresholds. Folding starts when the live turns pass `high` (600 tokens) and continues until they are down to `low` (300). With a single threshold the summariser would run on every turn once the window was full. With two it ran 6 times in 60 turns.

The summariser is a separate model call with its own cost. The `overhead` column counts it: 3,546 tokens here, against a saving of about 55,000 compared with the full history. Summarising is a simple task, and a small, cheap model is normally used for it (chapter 9 covers choosing one).

Here is the summary at the end of the chat:

```text
Summary of the earlier conversation:  (6 summariser calls)
The customer is returning order A-4417, a pair of Aria Pro headphones. The box was opened, so the 15% restocking fee applies and the refund of $211.65 needs a human agent's approval. They also asked about order A-5220, which is still processing. They asked general questions about shipping, warranty and the returns process.
```

It reads well and it answers the order-number probes. It does not contain the label code, so the probe at turn 58 fails.

The summariser is scripted to drop the code, and you should know why that script is a fair picture. A summary is lossy by design: it is asked to say less. What it tends to lose is exactly what a support conversation later needs: identifiers, exact amounts, dates, the precise wording of what the customer agreed to, and anything that looked minor when it was said. A live model asked for "a summary in at most 80 words" might keep the code or might not, and you cannot tell from the prompt which. Two more problems appear with real models. Each fold summarises a summary, so small losses compound over a long conversation. And a summary can introduce an error, stating as settled something the customer only asked about; every later turn then treats that error as fact.

## A running memory note

The fix is to stop asking for a summary and ask for the thing you need. A **memory note** is a short structured list of the facts and decisions of the conversation, kept up to date as turns are folded away. The mechanics are identical to the summary; `memory_note_window()` is the same `FoldingWindow` with a different prompt:

```python
NOTE_PROMPT = """You maintain a memory note for a customer support conversation.
You are given the note so far and the next part of the transcript.
Return the updated note as a short bulleted list of facts and decisions.
Copy every identifier (order numbers, codes, amounts, dates) exactly as written.
Keep every line of the existing note unless the transcript changes it."""
```

The prompt differs from the summary prompt in three ways that matter with a live model. It asks for facts and decisions, not a narrative. It says identifiers are copied exactly. And it says existing lines stay unless contradicted, which limits the loss from repeated folding. The result:

```text
Memory note for this conversation:  (6 summariser calls)
- Return in progress: order A-4417 (Aria Pro wireless headphones, $249.00, delivered 12 November)
- Box was opened: 15% restocking fee, refund $211.65, needs a human agent's approval
- Returns label code: RL-88213
- Other order discussed: A-5220 (processing; customer chose to leave it unchanged)
- Speaker stopped charging after about ten months; customer may open a warranty claim later
```

All four probes pass, at 742 input tokens for the last request against 2,776 for the full history. The note also labels the two orders, which is what lets a live model answer "which order is the return?" without guessing.

The scripted note is perfect and a real one will not be. A note written by a model can still drop or garble something. Three habits reduce the risk. Keep code-extracted pins for the few facts that must never be wrong, alongside the note. Give the model tools to look facts up again (the order lookup returns the truth whatever the note says). And test it: a set of long conversations with probe questions, like the four here, is a small evaluation you can rerun whenever you change the window size, the prompt or the summariser model. Book 5 covers evaluation in depth.

Exercise 2 varies the window budget. With the note, even a 150-token window passes all four probes, at the price of 22 summariser calls. Without it, the window has to be 2,400 tokens, most of the conversation, before the probes pass.

## Store the conversation yourself

Every strategy above reads from the full history and none of them modifies it. That separation is deliberate. The messages in your database are the record of what was said. The request you send to the model is a view of that record, built fresh each time.

Keeping them apart gives you several things. You can change the trimming strategy, or the model, and apply it to conversations already in progress. A human agent taking over can read the real transcript, not a summary. You can debug a bad answer by rebuilding the exact request. And compliance questions (what did the assistant tell this customer on the 12th?) have an answer.

`ch07/store.py` is a minimal version on SQLite, with two tables:

```sql
CREATE TABLE conversations (
    id TEXT PRIMARY KEY,
    note TEXT NOT NULL DEFAULT '',
    folded_turns INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE messages (
    conversation_id TEXT NOT NULL REFERENCES conversations(id),
    seq INTEGER NOT NULL,
    body TEXT NOT NULL,
    PRIMARY KEY (conversation_id, seq)
);
```

Messages are append-only rows with a sequence number. The memory note and the count of turns it covers are stored on the conversation, because they are derived state that is expensive to recompute. Store tool calls and tool results as messages too, with their ids; they are part of the history the next request needs.

### Resuming later

Resuming is loading the rows and carrying on. The script runs 30 turns, saves, closes the database, then opens it again as a different process would:

```text
$ python -m ch07.store
saved 62 messages; note covers 21 turns
loaded 62 messages; note covers 21 turns
turn 45: Your order number is A-4417.  [pass]
turn 58: The label code you gave me is RL-88213.  [pass]
turn 60: Your order number is A-4417.  [pass]
stored messages after resume: 124
first request after resume: 672 input tokens
```

Three practical points about resuming.

Write each turn in one transaction. If the process dies after storing the assistant's tool call and before storing the result, the stored history ends in a state that the API rejects forever. Exercise 3 detects and repairs that on load.

Time has passed. When a customer returns three days later, facts in the note may be stale: the order that was "processing" has shipped. Tell the model how long ago the earlier part happened, and prefer looking things up again to trusting the note.

A provider's prompt cache (chapter 8) will have expired, so the first request after a long pause is billed in full. That is one more reason to resume from a note and a short window, not from 200 old turns.

## Trimming and prompt caching

Chapter 8 covers prompt caching properly. One fact from it shapes the design here. Providers charge much less for the part of a request that is identical, from the first token onward, to a recent request. In a chat that only appends, almost the whole of each request is such a repeated prefix. The moment you change something early in the request, everything after the change is billed at the full rate again.

Trimming changes something early. `ch07/cache_prefix.py` measures, for each strategy, how much of each request repeats the start of the previous request exactly:

```text
$ python -m ch07.cache_prefix
strategy                     reusable prefix    requests with no history reuse
full history                            97%                          0 of 61
token window (600)                      48%                         39 of 61
chunked window (400-800)                91%                          4 of 61
window + pinned facts                   49%                         40 of 61
window + memory note                    90%                          6 of 61
```

The plain sliding window drops its oldest turn on most requests. Each time, the first message of the request is different from last time, so nothing after the system prompt can be reused: 39 of 61 requests reuse no history at all. You have cut the token count and lost the discount on what remains.

The `chunked window` row is the fix. It trims rarely and in large steps: let the history grow to 800 tokens, then cut it to 400. Between cuts the request only grows at the end, so the prefix is stable, and only 4 requests in 61 start cold. The memory-note strategy behaves the same way because its two thresholds make it fold in batches; the note block changes on those 6 requests and is stable in between.

The general rules:

- Order the request from most stable to least: tool definitions and the system prompt, then pins and the note, then the turns.
- Change the early parts as seldom as you can, and in batches.
- Never rewrite old messages in place (fixing a typo, re-rendering a tool result, stripping something from turn 2). It breaks the cache from that point and gains nothing.

Whether to trim at all is then a real trade-off. With caching, an untrimmed conversation is much cheaper than the raw token count suggests, and it loses no information. Trimming still wins when conversations get long enough to hurt quality or approach the limit, when turns are far apart in time so the cache has expired anyway, or when most of the old content is bulky tool output nobody will need again.

## Memory across conversations

Everything so far concerns one conversation. A separate question is what the assistant should know when the same customer starts a new one next week. The mechanics are an extension of the memory note: at the end of a conversation, save the durable part of the note under the customer's id, and add it as a block when the next conversation starts. Exercise 4 does this in about 40 lines.

The hard parts are not mechanical. Deciding what is worth keeping, updating or deleting facts that stop being true, retrieving only the relevant memories once there are hundreds, and handling the privacy obligations of storing personal details are design problems of their own. Memory for agents is covered in Book 4 of this series. For now, the rule that carries over is the one from this chapter: memory is data in your database that you choose to put in the prompt. The model itself remembers nothing.

## Tool walkthrough: OpenAI Responses API conversation state

Everything above manages the message list in your own code. Providers also offer to hold the conversation for you. **Conversation state** is the general name for whatever must be carried from one turn to the next; provider-managed state means the provider stores it and you send a reference. This walkthrough uses OpenAI's Responses API. The code is from OpenAI's conversation state guide (https://developers.openai.com/api/docs/guides/conversation-state) and compaction guide (https://developers.openai.com/api/docs/guides/compaction), both checked on 1 December 2026. It was written from the documentation and was not executed for this book. The model name is the one the guide's examples use.

First, the manual approach, which is what this chapter's loop does. You keep the list and resend it; `store=False` tells OpenAI not to keep the response:

```python
from openai import OpenAI

client = OpenAI()

history = [{"role": "user", "content": "tell me a joke"}]

response = client.responses.create(
    model="gpt-6.2-astra",
    input=history,
    store=False,
)

# Add all response output items, including encrypted reasoning items, to the conversation
history += response.output

history.append({"role": "user", "content": "tell me another"})

second_response = client.responses.create(
    model="gpt-6.2-astra",
    input=history,
    store=False,
)
```

Second, chaining. Each stored response has an id, and passing it as `previous_response_id` continues from that response. You send only the new message:

```python
response = client.responses.create(
    model="gpt-6.2-astra",
    input="tell me a joke",
)

second_response = client.responses.create(
    model="gpt-6.2-astra",
    previous_response_id=response.id,
    input=[{"role": "user", "content": "explain why this is funny."}],
)
```

Third, a conversation object with its own durable id, which you create once and pass to every request:

```python
conversation = client.conversations.create()

response = client.responses.create(
    model="gpt-6.2-astra",
    input=[{"role": "user", "content": "What are the 5 Ds of dodgeball?"}],
    conversation=conversation.id,
)
```

Compared with the plain-Python version, this replaces the `history` list and the code that resends it. It does not replace the bill. The guide states that even with `previous_response_id`, all previous input tokens for responses in the chain are billed as input tokens. The provider is resending the history on your behalf; the growth curve from the start of this chapter is unchanged. It also does not replace trimming. For that, the same API has server-side compaction, enabled with one parameter on the request:

```python
response = client.responses.create(
    model="gpt-6.2-astra",
    input=history,
    store=False,
    context_management=[{"type": "compaction", "compact_threshold": 200000}],
)
```

**Compaction** is a provider's name for what `FoldingWindow` does: when the context passes a threshold, older content is replaced by a compact representation and the conversation continues. According to the guide, the compaction item OpenAI returns is encrypted and "not intended to be human-interpretable".

Anthropic offers the equivalent idea. Its compaction feature, in beta when checked on 1 December 2026 (https://platform.claude.com/docs/en/build-with-claude/compaction), replaces the older turns of a conversation with a summary that the model writes on the server. It comes in two forms: on demand, where you send a request asking for the summary and swap it in, and at a token threshold, where the API compacts inside an ordinary request once the input reaches a trigger you set. With the threshold form you append the whole response content to your message list as usual, not only its text, because the compaction block in it is what the next request continues from.

What you give up by handing over state:

- **Visibility and control.** You cannot read an encrypted compaction item, check what it kept, or pin the label code. With your own note you can read it, test it and change the prompt.
- **The source of truth.** OpenAI's guide says response objects are kept for 30 days by default, while items in a conversation object are not subject to that limit. Either way the record lives on someone else's system under their retention rules. Most products need their own copy anyway: to show the transcript in the UI, for human handover, for audit.
- **Portability.** A response id or a compaction item means nothing to another provider. If chapter 14's fallback to a second provider is part of your design, you need the message list.
- **Data handling.** Stored state may not be compatible with a zero-data-retention agreement; check before relying on it.

A reasonable position: store the conversation yourself always, and treat provider state and compaction as conveniences on top, most useful for long agent runs where the content is bulky tool output and nobody needs to audit a summary. Frameworks such as LangGraph offer their own conversation memory components, which are a third place the same logic can live.

## Common mistakes

- **Sending the full history forever.** It works in every demo, because demos are short. Decide the policy before launch and test with a 100-turn conversation.
- **Trimming by message count.** It splits tool calls from their results and has no relation to cost. Trim whole turns against a token budget.
- **Trimming the system prompt or the newest user message.** Both must always be in the request. Budget the history after reserving room for them and for the reply.
- **Trusting a summary with identifiers.** Order numbers, amounts and dates belong in pinned facts or a memory note that is told to copy them exactly.
- **Mutating the stored history.** Once you overwrite old turns with a summary, you cannot change strategy, debug, or show a human the real transcript.
- **Summarising on every turn.** Use two thresholds so the summariser runs occasionally, and so the start of the prompt stays stable for caching.
- **Assuming provider-managed state reduces cost.** It reduces the code you write. The earlier turns are still billed as input.
- **Having no test for memory.** A probe question at turn 45 of a scripted long conversation would have caught Helpline's bug before a customer did.

## Summary

A chat resends its history on every turn, so request size grows linearly and total cost roughly quadratically, until the context limit turns the growth into a hard error. The base technique is a sliding window of whole turns measured in tokens, which keeps tool calls with their results. A window forgets, and sometimes substitutes a wrong fact for a missing one, so early information that matters is carried separately: pinned facts for what code can identify, and a model-written memory note of facts and decisions for the rest. A prose summary is the weaker form of the note because it drops specifics. The full conversation lives in your database and requests are views of it, which makes resuming, debugging and changing strategy possible. Trim in batches and keep the stable parts first so prompt caching keeps working. Provider-managed state and compaction move this logic to the provider at the cost of visibility, portability and ownership of the record.

## Terms introduced

- **conversation history**: the ordered list of all messages exchanged in a conversation so far.
- **turn**: one user message together with the assistant's reply and any tool calls and tool results made to produce it.
- **trimming**: sending only part of the conversation history in a request, usually by dropping the oldest turns.
- **sliding window**: a trimming rule that keeps the most recent turns that fit within a fixed budget.
- **conversation summary**: a short model-written text that replaces older turns in the request.
- **pinned fact**: a piece of information kept outside the trimmed history and included in every request.
- **memory note**: a structured, running list of a conversation's facts and decisions, updated as older turns are dropped.
- **compaction**: a provider feature that automatically replaces older context with a shorter representation when the conversation grows large.
- **conversation state**: whatever must be carried from one turn to the next for the conversation to continue, held either by your application or by the provider.

## Interview questions

**1. A user reports that your chatbot gets slower and more expensive the longer they use it. Why, and what do you do?**

The API is stateless, so every request carries the whole history. Request size grows linearly with the number of turns and the cumulative input cost grows roughly quadratically; latency grows because the model reads everything before answering. I would first check whether prompt caching is working, since an append-only chat is nearly all cacheable prefix. Then I would add a token-based window over whole turns with a memory note for older content, and test it with long scripted conversations that ask about early facts.

**2. Why is `messages[-20:]` a bad way to trim a conversation?**

It counts messages, which have no fixed size, so it controls neither cost nor the context limit. It can also cut between an assistant message containing a tool call and the tool result that follows, or start the list on a non-user message; providers reject such requests. Trim by whole turns, where a turn runs from a user message up to the next one, and measure the budget in tokens.

**3. When would you use pinned facts, and when a summary or memory note?**

Pinned facts are for information I can identify with code or already hold in my own data: the customer's id, the order under discussion, their plan. They are cheap and exact but only cover what I anticipated. A memory note written by a model covers the open-ended rest: decisions, preferences, things already tried. I would use both, with the pins for anything that must never be wrong, and tell the note prompt to copy identifiers exactly.

**4. What does a conversation summary lose, and how do you limit the damage?**

It loses specifics: identifiers, amounts, dates, exact commitments, and details that looked unimportant when summarised. Repeated summarising of summaries compounds the loss, and a summary can assert something that was only discussed. I limit it by asking for a structured note of facts and decisions instead of prose, updating incrementally with an instruction to keep existing lines, keeping recent turns verbatim, keeping the full transcript in my database, and measuring with probe questions over long conversations.

**5. Where should conversation history be stored, and why not rely on the provider?**

In my own database, append-only, with tool calls and results included. That gives me the transcript for the UI, human handover and audit; lets me rebuild any request to debug it; lets me change trimming strategy or provider; and keeps retention under my control. Provider-managed state is convenient but has its own retention rules, is opaque where compaction is involved, is tied to one vendor, and does not reduce the input tokens billed.

**6. How does trimming interact with prompt caching?**

Caching discounts the part of a request that exactly repeats the start of a recent request. An append-only conversation is almost entirely such a prefix. A sliding window that drops the oldest turn every request changes the start of the message list each time, so everything after the system prompt is billed in full. The fix is to trim in batches (grow to a high mark, cut to a low mark), keep stable content first, change the summary or note block rarely, and never edit old messages in place.

**7. A customer comes back to a chat after three days. What changes?**

Mechanically I load the stored messages and the memory note and continue. But the provider's cache has expired, so I want a compact request, not hundreds of old turns. Facts may be stale, so I tell the model how much time has passed and have it look up order status again instead of trusting the note. And I check the stored history is valid, for example that it does not end in a tool call without a result from a crashed request.

**8. What is compaction, and what do you give up by using a provider's version?**

Compaction automatically replaces older context with a summary or compact representation when the conversation passes a token threshold; it is the provider-run version of a folding window. I give up visibility into what was kept (some providers return an opaque item), control over the prompt that decides what matters, and portability to another model or provider. It suits long agent runs with bulky tool output. For a support chat where specific identifiers must survive, I would keep my own note or at least my own pins alongside it.

## Exercises

Solutions are in `code/ch07/solutions/`.

1. **Pin the label code.** Extend the pinned-facts strategy so that the returns label code is pinned as well as the order numbers, and confirm that all four probes pass. If the customer gives two label codes, which should the model see? Solution: `ex1_pin_label.py`.
2. **Window size against memory.** Run the plain token window and the memory-note window with budgets from 150 to 4,800 tokens. Record which probes pass, the total input tokens, and the number of summariser calls. At what budget does the plain window first pass every probe, and what does that budget cost? Solution: `ex2_window_budgets.py`.
3. **Repair a broken history.** Simulate a crash that stores the assistant's tool call but not the tool result. Write a function that detects the invalid history on load and repairs it by dropping the unfinished turn. Solution: `ex3_resume_guard.py`.
4. **Memory across conversations.** At the end of the 60-turn chat, save the memory note under a customer id. Start a new conversation with an empty message list and show that the assistant can answer "which order is my return under?" only when the saved note is added to the prompt. Add wording that warns the model the note may be out of date. Solution: `ex4_user_memory.py`.
