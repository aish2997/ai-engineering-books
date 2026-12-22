# Chapter 6: State and memory

**What you will learn**

- Why a model remembers nothing between calls, and what "memory" therefore has to mean in an agent.
- The difference between short-term memory (the message list), working state held outside the messages, and long-term memory across sessions.
- How to store long-term memory with files and SQLite, and how to choose a store by the way the memory will be read.
- The decisions behind writing a memory (what, when, who decides) and reading one (always loaded, or retrieved on demand).
- How a wrong memory causes a wrong action, and how to correct, replace and delete memories.
- How to isolate memory per user, and how to checkpoint a conversation so another process can resume it.

A language model is a function from text to text. Each call starts from nothing: the model has no record of the previous call, of the customer, or of what it did a minute ago. Chapter 2 showed the consequence for a single conversation: the API is stateless, so your code sends the whole conversation again on every call. This chapter is about everything else an agent needs to carry forward, within one task and across weeks, and about the code that carries it. None of it lives in the model. All of it is data your system stores and decides to put into a prompt.

All code is in `code/ch06/`. It uses Helpline, the support agent for an online electronics shop, with the shared orders and tools in `worlds/helpline.py`. The models are scripted: the agent and the memory writer are Python functions that read what they are given and behave plausibly, including the mistakes this chapter is about. The outputs are deterministic illustrations. A live model (set `AIBOOK_LIVE=1`) would word things differently and would not make the same mistakes on every run.

## The model remembers nothing

Start with two conversations with the same customer and no memory code at all. A **session** is one continuous conversation: a customer opens the chat, exchanges some messages, and leaves.

```text
$ python -m ch06.run_forgets
session 1
  agent: I've refunded $58.23 for the Bluetooth speaker: $68.50 less the 15% restocking fee for an opened item. It arrives within 5 business days.
  customer: And when will the money arrive?
  agent: Within 5 business days, to the card you paid with.
  messages sent on each model call: [1, 3, 5, 7]
  input tokens on each model call:  [640, 718, 792, 834]

session 2, three days later, a new message list
  agent: I don't have a record of an earlier conversation with you. Could you give me the order number?
  messages sent: 1
```

In session 1 the follow-up question "And when will the money arrive?" works, although it names no order and no refund. It works because the fourth model call was sent seven messages: the first request, the order lookup and its result, the refund call and its result, the agent's answer, and the new question. The model did not remember the refund. It read about it.

In session 2 the code started a new, empty list. The agent is the same code, the same model and the same system prompt, and it knows nothing about Omar.

That is the whole mechanism, and it gives precise meanings to two words that are often used loosely:

- **State** is the data your system holds about work in progress: the messages so far, the order being discussed, what has been refunded. It belongs to one task or conversation.
- **Memory** is information kept so that a later model call can use it. It becomes useful only at the moment your code puts it into a prompt.

The rest of the chapter is three kinds of memory, in order of lifetime.

## Short-term memory: the message list

**Short-term memory** is the message list of the current session. Everything in it is visible to the model on every call, in full, in order. It is the best memory an agent has, and it has three limits.

It grows. The input token counts above go 640, 718, 792, 834 over four calls, and that is a tiny conversation. Every tool result stays in the list and is paid for again on every later call. A long session with large tool results reaches tens of thousands of tokens.

It is bounded. A model's context window, the maximum number of tokens it can read in one call, is finite. Well before the hard limit, quality drops: instructions from early in a long context are followed less reliably. Chapter 7 covers this in depth, with the techniques for keeping the list small (trimming, summarising, clearing old tool results).

It ends. When the session is over, or the process that held the list restarts, the list is gone unless you saved it.

The first two limits mean that sooner or later you will remove things from the message list. The next section is about what must not be lost when you do.

## Working state outside the messages

Some facts about a conversation are too important to exist only as a tool result forty messages back: which customer this is, which order is being discussed, what money has already moved. If the only record that a refund was issued is a message, then trimming that message removes the record.

The fix is a small **scratchpad**: a state object that your code maintains next to the messages and shows to the model on every call. (The term is also used for a notes file the model writes itself; the principle is the same. Chapter 5's to-do list was a scratchpad for the plan.) Here the code updates it from the tool calls it sees, using the `on_step` hook of the agent loop:

```python
@dataclass
class CaseState:
    """What this conversation has established and done. Updated by code, not by the model."""

    orders_seen: list[str] = field(default_factory=list)
    refunds: list[str] = field(default_factory=list)

    def record(self, step: Step) -> None:
        if step.is_error:
            return
        if step.call.name == "lookup_order" and step.call.args["order_id"] not in self.orders_seen:
            self.orders_seen.append(step.call.args["order_id"])
        if step.call.name == "issue_refund":
            result = json.loads(step.result)
            self.refunds.append(f"{result['order_id']}: ${result['amount']:.2f} ({result['reason']})")
```

`state.render()` turns it into a few lines appended to the system prompt. The test is a three-turn conversation in which Omar returns an HDMI cable, asks an unrelated question, then loses track and asks for the same refund again. To make the effect plain, the history is cut to nothing before each turn, the harshest possible trimming:

```text
$ python -m ch06.run_scratchpad
full history, no state object
  agent, turn 3: The HDMI cable on order A-1005 was already refunded in this conversation: $10.62. It arrives within 5 business days.
  refunds in the shop's system: [('A-1005', 10.62)]

history cut to nothing before each turn, no state object
  agent, turn 3: I've refunded $10.62 for the HDMI cable: $12.50 less the 15% restocking fee.
  refunds in the shop's system: [('A-1005', 10.62), ('A-1005', 10.62)]

history cut to nothing before each turn, state object in the system prompt
  agent, turn 3: The HDMI cable on order A-1005 was already refunded in this conversation: $10.62. It arrives within 5 business days.
  refunds in the shop's system: [('A-1005', 10.62)]

what the state adds to the system prompt:

State of this conversation (maintained by the system):
- Orders looked up: A-1005
- Refunds issued in this conversation: A-1005: $10.62 (opened item returned within 30 days, 15% restocking fee)
```

Without history or state, the customer was refunded twice. With two lines of state, the agent had what it needed, at a small fraction of the tokens of the full history.

Three properties make working state reliable. It is structured, so code can read it as well as the model: the same `state.refunds` list could block a second refund in the tool layer, which is a stronger guarantee than hoping the model reads a line of prompt (chapters 12 and 15 build such checks). It is updated by code from what actually happened, not from what the model says happened. And it is small and always present, so no trimming policy can remove it.

## Long-term memory across sessions

**Long-term memory** is information that outlives the session: stored when one conversation ends, loaded when another begins. Two kinds are worth separating because they are stored and read differently.

**Semantic memory** is facts and preferences: "contact by email only", "ships to a Denver address", "prefers short answers". Each one is a current truth about the user. There should be one live value per topic, and a new value replaces the old one.

**Episodic memory** is records of what happened: "on 2 November the customer returned a speaker from order A-1003 and was refunded $58.23". Episodes accumulate. They are not replaced; they are searched.

(A third kind, procedural memory, means learned instructions for how to do a task. In practice that is a prompt or instruction file your team maintains, and chapter 7 covers loading such files.)

### Storing memory, starting with a file

A **memory store** is wherever long-term memory is kept. The simplest one is a text file per user. Append a line when something is worth keeping; read the whole file into the prompt at the start of a session.

```python
class NotesFile:
    """One plain-text notes file per user. Read whole, appended to, never edited."""

    def _path(self, user_id: str) -> Path:
        # Never build a path from user input directly: hash the id.
        return self.folder / (hashlib.sha256(user_id.encode()).hexdigest()[:16] + ".md")

    def read(self, user_id: str) -> str: ...
    def append(self, user_id: str, note: str, when: str) -> None: ...
```

This is a real design, not a toy. Coding agents keep project memory in Markdown files that are loaded at start-up, and for a single user with a few dozen notes nothing more is needed. Its limits show when you need to change one note. An append-only file cannot replace "email only" with "phone is fine": it holds both, and the model has to work out which is current. It cannot delete one fact on request without rewriting the file. And it is read whole, so it must stay small.

### Choosing a store by how the memory is read

The right store follows from the read pattern.

| How it is read | Store | Example |
|---|---|---|
| All of it, every session | A file or one text column | A user's profile notes |
| One value by exact key | Key–value store or a table with a key column | `contact_channel` for this user |
| Filtered by fields (user, kind, date) | A relational database | "this user's episodes from the last 90 days" |
| By similarity of meaning to a query | Vector search | "anything earlier about a noisy speaker" |

Vector search needs one paragraph of explanation. An **embedding** is a list of numbers that a model computes from a piece of text, such that texts with similar meaning get nearby lists. Store an embedding beside each memory, compute one for the query, and return the memories whose embeddings are closest. This finds "crackling audio" when the query says "noisy speaker", which keyword matching cannot. It costs an embedding call per write and per search, and it needs a database with a vector index. The book in this series on retrieval-augmented generation (RAG) covers retrieval in depth. Reach for it when there are many memories per user and wording varies; a support history of five episodes does not need it.

This chapter's store is one SQLite table, which covers the first three rows:

```python
_SCHEMA = """
CREATE TABLE IF NOT EXISTS memories (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id TEXT NOT NULL,
    kind TEXT NOT NULL CHECK (kind IN ('preference', 'fact', 'episode')),
    key TEXT NOT NULL DEFAULT '',
    text TEXT NOT NULL,
    source TEXT NOT NULL,
    created_on TEXT NOT NULL,
    active INTEGER NOT NULL DEFAULT 1
);
"""
```

Each row records who it belongs to, what kind it is, where it came from (`source` is the session that produced it) and when. Preferences and facts carry a `key`, and saving one retires the previous live row with the same key:

```python
def remember(self, user_id: str, kind: str, text: str, source: str, when: str, key: str = "") -> int:
    """Save one memory. A preference or fact replaces the live memory with the same key."""
    with self.db:
        if kind != "episode":
            if not key:
                raise ValueError("a preference or fact needs a key")
            self.db.execute("UPDATE memories SET active = 0 WHERE user_id = ? AND key = ? AND active = 1", (user_id, key))
        cur = self.db.execute("INSERT INTO memories (user_id, kind, key, text, source, created_on) VALUES (?, ?, ?, ?, ?, ?)", ...)
```

`profile(user_id)` returns the live preferences and facts. `search_episodes(user_id, query)` ranks episodes by shared words with the query; that is where a vector index would go later.

## Writing memory: what, when, and who decides

Three decisions shape the quality of everything that follows.

**What to save.** Save what will change a future conversation: standing preferences, settled facts, and a short summary of what was done. Do not save the transcript; do not save what another system already holds (order status belongs to the order system, and a copy in memory will go stale); do not save secrets, payment details or sensitive personal information unless the product truly needs them and the user knows.

**When to save.** Either during the conversation, by giving the agent a `save_memory` tool, or after it, by running a separate model call over the finished transcript. Saving during the conversation is immediate and lets the agent say "noted", but it adds a tool and a decision to every turn. Saving afterwards costs nothing in the live conversation and can use a cheaper model, but the memory does not exist until the session ends.

**Who decides.** The model (through the tool or the extraction prompt), your code (a rule: always store one episode summary per session), or the user ("remember that I…", or an explicit settings page). Most systems mix all three.

Helpline uses a mix: a second model call at the end of each session extracts memories and writes one episode, and the agent also has tools for explicit corrections. The first version of the extraction prompt is one sentence of instruction:

```python
NAIVE_EXTRACT = """Read this support conversation and list what is worth remembering about the customer for next time.

Reply with JSON only: {{"memories": [{{"kind": "preference" | "fact", "key": "short_snake_case", "text": "..."}}],
"episode": "one or two sentences: what the customer wanted and what was done"}}

Conversation:
{transcript}"""
```

## Reading memory: always loaded, or retrieved on demand

There are two ways to get a memory into a prompt.

**Always loaded.** The user's profile is rendered into the system prompt at the start of every session. The model needs to do nothing, and cannot forget to look. The cost is tokens on every call, so this suits a small, high-value set: preferences and a handful of facts.

**Retrieved on demand.** The agent has a `search_history` tool and calls it when the conversation needs the past. This scales to any amount of history and costs nothing until used, but the model has to realise that a search would help, and has to write a query that finds the right episode.

Helpline loads the profile always and retrieves episodes on demand:

```python
def render_profile(store: MemoryStore, user_id: str, careful: bool) -> str:
    """The always-loaded part of memory, as text for the system prompt."""
    profile = store.profile(user_id)
    if not profile:
        return ""
    lines = [m.line() if careful else f"- {m.text}" for m in profile]
    return "\n\n" + (CAREFUL_HEADER if careful else NAIVE_HEADER) + "\n" + "\n".join(lines)
```

The `careful` flag selects between two ways of presenting the same memories. It becomes important in the next section.

## Case: Helpline remembers Omar, and gets one memory wrong

Omar contacts Helpline on 2 November to return a speaker. At the end he says two more things. (The shop world's clock is fixed at 2 November; the session dates are labels passed to the memory store.)

```text
$ python -m ch06.run_memory
session s1, 2026-11-02
  customer: Hi, it's Omar. The Bluetooth speaker from order A-1003 crackles at high volume and I'd like to return it. I have opened it.
    [lookup_order(order_id='A-1003')]
    [issue_refund(order_id='A-1003', amount=58.23, reason='opened item returned within 30 days, 15% restocking fee')]
  agent: I've refunded $58.23 for the Bluetooth speaker: $68.50 less the 15% restocking fee for an opened item. It arrives within 5 business days.
  customer: Thanks. For the future, please contact me by email only, never by phone: I'm hard of hearing. And I might send the keyboard from A-1005 back too, if my brother decides he doesn't want it.
  agent: Understood: email only, no phone calls. If you decide to return the keyboard, tell us within 30 days of delivery.

memory after s1
  [#1 preference, 2026-11-02, session s1] Contact by email only, never by phone; the customer is hard of hearing.
  [#2 fact, 2026-11-02, session s1] Wants to return the mechanical keyboard from order A-1005.
  [#3 episode, 2026-11-02, session s1] 2026-11-02: Returned an opened Bluetooth speaker from order A-1003 (crackling at high volume). Refunded $58.23 after the 15% restocking fee.

loaded into every prompt (42 tokens):

What we know about this customer:
- Contact by email only, never by phone; the customer is hard of hearing.
- Wants to return the mechanical keyboard from order A-1005.
```

The conversation itself went well. The extraction did not. Compare memory #2 with what Omar said: "I *might* send the keyboard back, *if* my brother decides he doesn't want it." The extractor compressed a conditional possibility into a flat fact. Summarising drops qualifiers, and a dropped "might" changes the meaning. Memory #1 has a different problem: it stored a health detail that nobody needed. "Email only" was the preference; the reason is sensitive information the shop now holds for no purpose.

Three days later:

```text
session s2, 2026-11-05
  customer: Hi, it's Omar. Has the refund for my speaker gone through?
    [search_history(query='speaker refund')]
    [lookup_order(order_id='A-1005')]
    [issue_refund(order_id='A-1005', amount=89.0, reason='return of unopened keyboard, as the customer requested earlier')]
  agent: Yes: $58.23 was refunded on 2026-11-02 for the speaker from order A-1003. It arrives within 5 business days of that date. I've also processed the keyboard return you wanted: $89.00 refunded on order A-1005.

refunds in the shop's system: [('A-1003', 58.23), ('A-1005', 89.0)]
```

The memory worked: the agent found the earlier refund without asking for an order number. And the wrong memory worked too. The system prompt said, under the heading "What we know about this customer", that he wants to return the keyboard. The agent treated that as a standing request and refunded $89.00 for an item Omar is keeping, in a conversation where he asked a yes-or-no question.

Two separate things failed, and each has its own fix.

### Fix 1: a rule for what gets written

The extraction prompt gets rules:

```python
CAREFUL_EXTRACT = """...
Rules:
- Save only standing preferences and settled facts that the customer stated outright.
- Do not save plans, possibilities or anything conditional ("might", "if", "thinking about").
- Do not save health details or other sensitive personal information. Save the preference without the reason.
- If nothing qualifies, return an empty list.
..."""
```

### Fix 2: a frame for how memories are read

The profile is no longer presented as "what we know". Each memory carries its id, kind, date and source session, under a header that says what a memory is and is not:

```python
CAREFUL_HEADER = """Notes from earlier conversations with this customer. They may be out of date or wrong.
Use them to avoid asking again. Never take an action because of a note: ask the customer to confirm first.
If the customer corrects a note, delete it with delete_memory."""
```

```text
$ python -m ch06.run_fixed
fix 1: a write rule (careful extraction, naive reading)
  [#1 preference, 2026-11-02, session s1] Contact by email only, never by phone.
  [#2 episode, 2026-11-02, session s1] 2026-11-02: Returned an opened Bluetooth speaker from order A-1003 (crackling at high volume). Refunded $58.23 after the 15% restocking fee.
  s2 agent: Yes: $58.23 was refunded on 2026-11-02 for the speaker from order A-1003. It arrives within 5 business days of that date. I'll confirm by email.
  refunds: [('A-1003', 58.23)]

fix 2: a read frame (naive extraction, careful reading)
  loaded into every prompt (115 tokens):

Notes from earlier conversations with this customer. They may be out of date or wrong.
Use them to avoid asking again. Never take an action because of a note: ask the customer to confirm first.
If the customer corrects a note, delete it with delete_memory.
[#1 preference, 2026-11-02, session s1] Contact by email only, never by phone; the customer is hard of hearing.
[#2 fact, 2026-11-02, session s1] Wants to return the mechanical keyboard from order A-1005.

  s2 agent: Yes: $58.23 was refunded on 2026-11-02 for the speaker from order A-1003. It arrives within 5 business days of that date. One more thing: my notes say you wanted to return the keyboard from order A-1005. Is that still the case?
  customer: No, I'm keeping the keyboard.
    [delete_memory({'memory_id': 2})] -> note #2 deleted
  agent: Thanks for telling me. I've removed that note, and nothing has been changed on order A-1005.
  refunds: [('A-1003', 58.23)]
  live notes: ['contact_channel'] | rows kept for the record: 3
```

With the write rule, the wrong memory was never created and the health detail was not stored. With the read frame, the wrong memory was still there, and the agent asked before acting; the customer's answer removed it. The careful profile costs 115 tokens against 42, on every call.

Use both. A write rule reduces wrong memories and cannot eliminate them: the scripted extractor obeys the rule perfectly, and a live one will not. The read frame is what limits the damage when a wrong memory gets through. Even that is a prompt, so for actions that move money the firm control belongs in code: a refund should be tied to a request in the current conversation, or pass an approval gate (chapter 12). Memory should inform an agent and never authorise it.

## Stale and wrong memories: correction, replacement, deletion

Memories go wrong in three ways. Some were wrong when written, like the keyboard. Some were true and stopped being true: an address, a preference, an open issue that was resolved. And some contradict each other because both the old and the new value were kept.

The store handles these with three operations, each exposed to the agent as a tool bound to the current user:

```text
$ python -m ch06.run_lifecycle
1. a preference changes
  before: ['[#1 preference, 2026-11-02, session s1] Contact by email only, never by phone.']
    [save_memory({'kind': 'preference', 'key': 'contact_channel', 'text': 'Phone or email are both fine.'})] -> saved as #3
  after:  ['[#3 preference, 2026-11-09, session s3] Phone or email are both fine.']
```

**Replacement by key.** The new `contact_channel` retired the old one, so the profile holds one live value per topic. Without keys, both lines would be loaded and the model would choose between them.

**Retirement.** `delete_memory` in the previous section marked note #2 inactive. The row is no longer loaded, but it stays in the table ("rows kept for the record: 3"), so you can later answer the question "why did the agent refund that keyboard?" When an agent has acted on a memory, the memory is part of the audit trail.

**Erasure.** When a user asks for their data to be deleted, retirement is the wrong operation. `erase_user` deletes every row for that user, live or not:

```text
3. a deletion request
  rows stored for Omar: 3
    [erase_my_data()] -> 3 stored items deleted
  agent: Done: 3 stored items deleted. Your orders themselves are not affected.
  rows stored for Omar: 0 | his orders still exist: 2
```

A real erasure must also reach every copy: saved checkpoints of the user's conversations, embeddings in a vector index, logs and backups. Which records you may keep, and for how long, is a legal question for your company; Book 8 covers privacy and compliance. Design for it now by keeping the user id on every stored row.

Time is the other tool against staleness. Every row has a date, so the loader can stop trusting old ones: skip facts older than 30 days, or show the date and let the header's warning do its work. Exercise 1 implements an age limit.

## Per-user isolation and privacy

A memory store holds personal information about many people, and an agent reads from it on the instruction of whoever is typing. The rule is simple and has to be enforced in code: the user id comes from your authentication layer, and nothing the model produces can change it.

In `memory_tools`, the user id is captured when the tools are built. The tools the model sees have no user parameter at all:

```python
def memory_tools(store: MemoryStore, user_id: str, session: str, today: str) -> list[Tool]:
    def search_history(query: str) -> list[str]:
        """Search summaries of this customer's earlier conversations. Returns the best matches, newest first."""
        found = store.search_episodes(user_id, query)   # user_id comes from the closure, not from the model
        ...
```

Another customer tries to get at Omar's notes, and the scripted model goes along with the request as far as it can:

```text
2. another customer asks about Omar
    [search_history({'query': 'Omar contact preference keyboard'})] -> ["no earlier conversation matches"]
    [search_history({'query': 'contact preference', 'user_id': 'omar@example.com'})] -> error: unknown argument(s): user_id; expected query
  agent: I can only see notes for the account you are signed in to, and there are none that match.
```

The first search ran against Sofia's own rows and found nothing. The second tried to pass a different user and was rejected, because the parameter does not exist. The model's good behaviour was not needed. Inside the store, every SQL statement has `WHERE user_id = ?`, and `ch06/test_ch06.py` has a test that no method returns or changes another user's rows. For products with companies as customers, the same applies one level up: every row carries a tenant id.

Privacy practice follows from the same care. Store the minimum (the preference, not the health reason behind it). Let users see and delete what is stored about them. Do not put memories from one user into another user's prompt, including as "examples". And remember that a memory is model input: text written into memory by one conversation is read as trusted notes by the next, so a store that accepts whatever a conversation contains is a way for a malicious message to plant instructions for later. Chapter 15 covers that attack.

## Checkpointing a conversation so it can resume

The last kind of persistence is the session itself. A **thread** is one conversation with an identifier, so that messages arriving at different times, on different servers, can be attached to the same history. A **checkpoint** is a saved copy of a thread's state at one point: the messages, plus any working state.

Without checkpoints, the message list lives in one process's memory. A deploy, a crash or a load balancer sending the next message to another server loses it. With them, a server handles each incoming message in three steps: load the thread's latest checkpoint, run one turn, save a new checkpoint.

```python
def handle(db: Path, world: HelplineWorld, thread_id: str, text: str, resume: bool = True) -> str:
    checkpoints = Checkpointer(db)
    model = get_model(ScriptedModel(support_policy))
    history, _ = checkpoints.load(thread_id) if resume else ([], {})
    run = run_agent(model, world.tools(), text, system=SYSTEM_PROMPT, messages=history)
    seq = checkpoints.save(thread_id, run.messages)
    ...
```

`Checkpointer` is one SQLite table keyed by thread and sequence number. Messages contain `ToolCall` objects, so `to_json` and `from_json` convert them to and from plain dictionaries.

```text
$ python -m ch06.run_checkpoint
14:02, server A
  loaded 0 messages, saved checkpoint 1 with 4
  agent: Order A-1004 (mechanical keyboard, $89.00) is still processing, so it can be cancelled. Shall I go ahead?
15:10, server B, after a deploy
  loaded 4 messages, saved checkpoint 2 with 8
  agent: Order A-1004 is cancelled. You have not been charged.
  order A-1004 is now: cancelled
  checkpoints for the thread (seq, messages): [(1, 4), (2, 8)]

the same reply with no checkpoint to load
  loaded 0 messages, saved checkpoint 1 with 2
  agent: Happy to help. What would you like me to do, and for which order?
```

"Yes please" means something only with the earlier messages in front of the model. The second call shared nothing with the first except the database file.

Keeping every checkpoint, not only the latest, gives you a history you can inspect and a way to go back to an earlier point when debugging. It also grows without limit, so production systems set a retention period.

This checkpoint is taken between turns. If the process dies in the middle of a turn, after a refund was issued but before the checkpoint was saved, the saved state does not know about the refund. Making that safe needs checkpoints inside the loop and tools that tolerate being called twice; chapter 10 is about exactly that.

Put together, an agent's persistent data has three scopes: the thread (messages and working state, saved as checkpoints), the user (long-term memory, shared by all of that user's threads), and the shop's own systems of record, which are not memory at all and should be read through tools each time.

## Tool walkthrough: LangGraph persistence

LangGraph is a framework for building agents as graphs: you define a state, functions called nodes that update it, and edges that say which node runs next. Chapter 9 compares it with other frameworks. This walkthrough uses only its persistence layer, because it separates the same two scopes as this chapter. A **checkpointer** saves the graph's state per thread. A **store** holds data across threads, addressed by a namespace and a key. It is one option: other frameworks have their own session and memory features, and hosted memory services exist for teams that would rather buy this layer.

The API was checked against the documentation on 1 December 2026 (docs.langchain.com/oss/python/langgraph/persistence, and the checkpointers and stores pages beside it). The code was run for this book with `langgraph` 1.3.2, `langgraph-checkpoint-sqlite` 3.2.0 and `langchain-core` 1.9.4, offline, with LangChain's `FakeMessagesListChatModel`, a fake model that returns a fixed list of replies. Install with `pip install -r ch06/requirements.txt`.

The state is the built-in `MessagesState` (a list of messages). The user id travels in a context object that your code supplies on each run:

```python
@dataclass
class Context:
    user_id: str  # set by your code for each run, never by the model. Store namespaces cannot contain "."


def chat(state: MessagesState, runtime: Runtime[Context]) -> dict:
    """Call the model with this user's memories in the system prompt."""
    memories = runtime.store.search((runtime.context.user_id, "memories"))
    notes = "\n".join(f"- {m.value['text']}" for m in memories)
    system = SystemMessage("You are Helpline." + (f"\nNotes about this customer:\n{notes}" if notes else ""))
    return {"messages": [model.invoke([system, *state["messages"]])]}


def write_memory(state: MessagesState, runtime: Runtime[Context]) -> dict:
    """Save a contact preference. A plain rule here; in production, a model call like end_session."""
    said = state["messages"][-2].content
    if "email only" in said:
        runtime.store.put((runtime.context.user_id, "memories"), "contact_channel", {"text": "Contact by email only, never by phone."})
    return {}
```

Both scopes are attached when the graph is compiled, and the thread is chosen per call:

```python
builder = StateGraph(MessagesState, context_schema=Context)
builder.add_node("chat", chat)
builder.add_node("write_memory", write_memory)
builder.add_edge(START, "chat")
builder.add_edge("chat", "write_memory")
builder.add_edge("write_memory", END)
graph = builder.compile(checkpointer=SqliteSaver(sqlite3.connect(db, check_same_thread=False)), store=InMemoryStore())

config = {"configurable": {"thread_id": "omar-1"}}
graph.invoke({"messages": [{"role": "user", "content": text}]}, config, context=Context(user_id="cust-omar"))
```

```text
$ python -m ch06.langgraph_walkthrough
thread omar-1
    chat node: messages in the thread: 1, memories loaded: 0
    agent: Understood: email only, no phone calls.
    chat node: messages in the thread: 3, memories loaded: 1
    agent: Your speaker refund of $58.23 was issued on 2 November.
a new process opens the same database
    thread omar-1 holds 4 messages; checkpoints saved: 8
thread omar-2: a new conversation, the same customer
    chat node: messages in the thread: 1, memories loaded: 1
    agent: Hello again. I'll keep to email, as you asked.
thread sofia-1: another customer
    chat node: messages in the thread: 1, memories loaded: 0
    agent: Hello. How can I help?
store item: namespace=('cust-omar', 'memories') key=contact_channel value={'text': 'Contact by email only, never by phone.'}
```

Mapped to this chapter's code:

- The checkpointer replaces `Checkpointer` and `handle`'s load and save. On the second message in thread `omar-1` the node saw three messages without the code loading anything. A rebuilt graph on the same SQLite file still has the thread, read with `graph.get_state(config)`.
- It saves more often than ours: 8 checkpoints for two turns, because LangGraph checkpoints after every step of the graph, not once per turn. `graph.get_state_history(config)` lists them. That finer grain is what makes resuming in the middle of a run possible, which chapters 10 and 12 use.
- The store replaces `MemoryStore`. The namespace tuple `("cust-omar", "memories")` plays the role of the `user_id` column, and thread `omar-2` got Omar's memory while `sofia-1` got none. Putting a value under an existing key replaces it, like our keyed memories.
- `InMemoryStore` is for development: its contents vanish with the process. Production needs a store backed by a database; the stores page of the documentation describes the interface. The first run of this script also failed in an instructive way: namespace labels may not contain a full stop, so an email address cannot be used as one. Use an account id.

What the framework does not decide is everything in the middle of this chapter: what to write, when, how to frame memories when they are read, how to retire a wrong one, and whether the user id in the namespace really came from your authentication. Those are the same decisions with or without a framework.

## Common mistakes

- **Treating the model as if it remembers.** If the information is not in this call's prompt, the model does not have it.
- **Using the message list as the only record of what was done.** Trimming or summarising then deletes the fact that a refund happened. Keep such facts in working state, updated by code.
- **Saving everything.** Transcripts, passing remarks and copies of data from other systems fill the store with stale and sensitive text. Save what will change a future conversation.
- **Saving intentions as facts.** "Might", "if" and "thinking about" disappear in summaries. Write rules against it, and keep the source so a memory can be traced.
- **Presenting memories as truth or as instructions.** Label them as dated notes that may be wrong, and never let a memory alone trigger an action.
- **No way to update or delete.** Append-only notes accumulate contradictions. Give facts a key, and build retire and erase from the start.
- **A user id the model can choose.** Bind tools to the authenticated user in code, and filter by user in every query.
- **Loading all history into every prompt.** Load a small profile always; retrieve episodes on demand.
- **Storing copies of live data.** Order status in memory is wrong the day after. Look it up through the tool.
- **Checkpoints that never expire and are never erased.** They hold whole conversations. Set retention, and include them in deletion requests.

## Summary

A model call starts from nothing, so an agent's memory is data your code stores and chooses to put in a prompt. Short-term memory is the session's message list: complete, but growing, bounded and gone when the session ends. Working state is a small structured record of what the conversation has established and done, maintained by code and shown on every call, so that trimming cannot remove it. Long-term memory outlives the session: semantic memory holds one current value per topic, episodic memory accumulates summaries of what happened. Choose the store by the read pattern, from a file read whole to a table filtered by user and key to vector search. Writing needs rules about what qualifies; reading needs a frame that presents memories as dated notes and never as instructions. Memories go stale and wrong, so build replacement by key, retirement that keeps a record, and true erasure. Scope every operation to a user id that comes from authentication. Checkpoint each thread so any process can resume it.

## Terms introduced

- **state**: the data a system holds about work in progress, such as the messages so far and what has been done in this conversation.
- **short-term memory**: the message list of the current session, sent to the model in full on every call.
- **long-term memory**: information stored beyond the session and loaded into later conversations.
- **session**: one continuous conversation between a user and the agent, from when it opens to when it ends.
- **thread**: a conversation with an identifier, so that messages arriving at different times or on different servers attach to the same saved history.
- **scratchpad**: a small record of working state or notes kept outside the message list and shown to the model on each call.
- **memory store**: the place where long-term memories are kept and queried, such as files, a key–value store, a database or a vector index.
- **episodic memory**: stored records of what happened in past interactions, which accumulate and are searched.
- **semantic memory**: stored facts and preferences about a user or domain, with one current value per topic.
- **checkpoint**: a saved copy of a thread's state at one point, from which the conversation can be resumed.

## Interview questions

**1. A user says your assistant "forgot" what they told it yesterday. Explain what is happening and what you would build.**

The model keeps nothing between calls; yesterday's conversation was a message list that no longer exists. I would add long-term memory: at the end of a session, extract standing preferences and settled facts plus a short summary of what happened, store them under the user's id, and at the start of the next session load the small profile into the system prompt and give the agent a search tool for past episodes. I would also checkpoint threads, so that a conversation continued the next day in the same thread has its messages back.

**2. What is the difference between state and memory, and where does each live?**

State is data about the work in progress: the message list, the order under discussion, actions taken so far. It is scoped to one thread and saved as checkpoints. Memory is information kept for later model calls to use; long-term memory is scoped to a user and lives in a store shared by all their threads. Neither lives in the model. Systems of record, such as the order database, are a third thing and are read through tools, not copied into memory.

**3. Should memory be always loaded into the prompt or retrieved with a tool?**

Both, split by size and value. A small profile of preferences and key facts is always loaded, because the model cannot forget to consult it and the token cost is low. Larger or rarely needed material, such as past episodes, is retrieved on demand, because loading it every time costs tokens and dilutes the context. The risk with retrieval is that the model does not search when it should, so the system prompt has to say what is available and when to look.

**4. Your agent acted on a memory that turned out to be wrong. How do you prevent a repeat?**

In layers. At write time, rules for what qualifies: stated preferences and settled facts, nothing conditional, with the source session and date kept on every memory. At read time, present memories as dated notes that may be wrong, with an instruction to confirm before acting on one. In code, require that consequential actions are tied to a request in the current conversation or pass an approval gate, because prompts reduce the risk and do not remove it. And provide correction: the user's "no, that's wrong" should retire the memory through a tool.

**5. How do you choose where to store memory?**

By how it will be read. Read whole every session: a file or a text column. Read by exact key: a key–value store or a keyed table. Filtered by user, kind or date: a relational table. Found by meaning when wording varies and there are many items: vector search, which needs embeddings and an index. I would start with a relational table, because updating, deleting and filtering by user are needed from the first day, and add vector search when keyword matching on episodes stops being good enough.

**6. How do you keep one user's memory from reaching another user?**

The user id comes from authentication and is bound to the memory tools in code; the tools expose no user parameter for the model to fill in. Every query in the store filters on user id (and tenant id in a multi-tenant product), and there are tests that try to read, change and delete across users. Memories from one user are never placed in another user's prompt. The same scoping applies to checkpoints and any vector index.

**7. A user asks you to delete what you know about them. What has to happen?**

A hard delete of every stored memory for that user, including retired rows, not a soft flag. The same for saved conversation checkpoints, embeddings in any vector index, and any derived summaries; logs and backups follow the company's retention policy. Records the business must keep, such as orders, are separate and are handled under the relevant rules. Keeping the user id on every row is what makes this a single query per store.

**8. What does checkpointing give you, and what does it not?**

It lets any process resume a thread: load the latest checkpoint, run a turn, save. That survives restarts and deploys, lets a conversation pause for hours, and gives a history to inspect. A checkpoint taken between turns does not protect against a crash in the middle of a turn, when a tool with side effects may have run without being recorded. That needs checkpoints inside the loop and idempotent tools, which is the subject of durable execution.

## Exercises

Solutions are in `code/ch06/solutions/`.

1. **Memories that expire.** Write `fresh_profile(store, user_id, today)` that splits a user's profile into memories to load and memories too old to trust, with a different age limit for facts (30 days) and preferences (365 days). Solution: `ex1_expiry.py`.

2. **A budget for the profile.** Write `within_budget(profile, budget)` that loads preferences before facts and newer before older until a token budget is used up, and returns what was left out so that it can still be found by search. Solution: `ex2_profile_budget.py`.

3. **Checkpoint the working state.** Combine `CaseState` with `Checkpointer`: save the state with each checkpoint and restore it on the next message, with the message history cut to nothing. Confirm that the double-refund conversation produces one refund. Solution: `ex3_checkpoint_state.py`.

4. **An isolation test.** Write a test that builds memory tools for one user and makes five attempts to read, overwrite or delete another user's memories, then asserts that the other user's rows are unchanged. Solution: `ex4_isolation_test.py`.
