# Chapter 13: Frameworks or your own code

**What you will learn**

- What the provider SDKs already give you, what a framework such as LangChain or LlamaIndex adds on top, and what it costs.
- How the same feature looks written three ways: on a thin wrapper of your own, with LangChain, and with LlamaIndex.
- How to see exactly what a framework sent to the model, and why you should do that before trusting any of it.
- What belongs in a thin wrapper of your own and what does not.
- How to decide for a given team and task, how to adopt one piece of a framework without the rest, and how to keep your prompts and schemas portable.

Every chapter so far has called the model through one small interface, `model.chat(...)` in `common/llm.py`, and built everything else in plain Python: prompts as strings, a Pydantic model for the output shape, a loop for retries. Many teams do not work that way. They start from a **framework**: a library that sits between your code and the provider's SDK and supplies ready-made building blocks for prompts, parsing, document handling and multi-step pipelines.

This chapter does not tell you to use one or to avoid one. It shows what the layers are, builds one feature three ways, runs all three, and looks at what each one sent to the model. The comparison rests on those runs. Framework APIs change quickly, so the specific findings are tied to the versions listed below; the method for finding them is what lasts.

All code is in `code/ch13/`. The plain version needs only the book's core requirements. The framework versions need the packages in `code/ch13/requirements.txt`: `langchain` 1.5.2, `langchain-core` 1.8.5, `langchain-classic` 1.1.0 and `llama-index-core` 0.14.26, installed in a virtual environment on Python 3.11. Everything was run offline for this book on 1 December 2026, with no provider account.

## The three layers

When you build on a model API you are choosing how many layers to put between your code and the HTTP request.

**Layer 1: the provider SDK.** The official Python packages from Anthropic, OpenAI and Google. Chapter 2 used them. An SDK already gives you more than a way to send JSON:

- typed request and response objects, so your editor knows what `response.usage` contains;
- streaming helpers;
- automatic retries on rate limits and server errors, and a configurable timeout (chapter 14 covers both);
- typed exceptions, one class per kind of failure;
- helpers for structured outputs and tool calling (chapters 4 and 5);
- token counting, batches and file uploads.

What an SDK does not give you is anything above a single call. It has no opinion on where prompts live, how steps connect, or how you log. It also speaks only its own provider's dialect: the field names differ between providers, as the table in chapter 2 showed.

**Layer 2: a thin wrapper of your own.** A few dozen lines that every model call in your product goes through. `common/llm.py` is one. This chapter adds a second, `ch13/thin.py`, to show what such a wrapper should hold.

**Layer 3: a framework.** LangChain and LlamaIndex are the two this book looks at. Both are open-source Python libraries, both wrap many providers, and both have grown large. LangChain started from composing model calls into pipelines; LlamaIndex started from connecting models to your documents. Today they overlap heavily.

An **abstraction** is a simpler interface placed over something more detailed, so that you can use the detailed thing without handling every part of it. A function is an abstraction; so is an ORM over SQL. Each layer above is an abstraction over the one below. The question for every abstraction is the same: what does it hide, and will you need the hidden part? With model calls the hidden part is usually the prompt, and the prompt is the program.

## What a framework adds

Here are the building blocks, with a plain definition of each.

- **A model-neutral interface.** One way of calling a model that works across providers. You write `model.invoke(messages)` and the framework translates to whichever SDK is configured. Switching provider becomes a configuration change, at least for the features all providers share.
- **Prompt templates.** Objects that hold a prompt with placeholders and fill them in. Chapter 3 did this with Python strings and `str.format`.
- **Output parsers.** An **output parser** is a component that turns the model's text into a Python value: a string, a list, a validated Pydantic object. It usually also produces the format instructions to put in the prompt. Chapter 4 did this with `Record.model_validate_json`.
- **Document loaders and splitters.** A **document loader** reads a source (a PDF, a web page, a Notion workspace, a database table) and returns text plus metadata in a standard shape. A splitter cuts long text into chunks. There are hundreds of loaders between the two frameworks, and this is tedious code to write yourself.
- **Chains and pipelines.** A **chain** is a fixed sequence of steps, where the output of one is the input of the next: fill a template, call the model, parse the reply. Frameworks give you a way to declare the sequence and then run, stream or batch it as a unit.
- **Integrations.** Connectors to vector databases, search engines, caches and observability tools.
- **Tracing hooks.** Callbacks or events fired at each step, so that a logging or tracing tool can record what happened without you instrumenting every call.

Retrieval components (indexes, retrievers, query engines) are the largest part of both frameworks. They belong to Book 3; this chapter touches one query engine because it is the idiomatic way to ask a question about a document in LlamaIndex.

## What a framework costs

The costs are less visible than the benefits, because you pay them later.

**Indirection between you and the prompt.** When a framework component builds the prompt, the text the model receives is no longer in your repository. It is assembled at run time from your strings, the framework's default templates and whatever the component decides to add. You will see three examples below.

**Hidden prompts and hidden calls.** Some components make model calls of their own, with prompts their authors wrote. That is the service they provide, and it is documented, but it means the number of calls and the tokens spent are decided somewhere you did not write.

**Version churn.** Both libraries move fast and have reorganised their packages more than once. A concrete example from the version used here: LangChain's `OutputFixingParser` used to be imported from `langchain.output_parsers`; the current documentation says it now requires the separate `langchain-classic` package. Tutorials and answers written a year ago often no longer run as written. Pin your versions and read the migration notes before upgrading.

**Harder debugging.** A stack trace through a framework passes through many layers of generic machinery before it reaches your code. A failure such as "the parser raised" tells you what, and finding out why means inspecting what was sent and received.

**Vendor lock-in**, in a new place. **Vendor lock-in** means your code depends so much on one supplier's interfaces that leaving is expensive. A model-neutral interface reduces lock-in to a model provider. It replaces it with dependence on the framework's own classes, which is also lock-in if your prompts, schemas and control flow are all expressed in them.

None of these costs is a reason to refuse frameworks. They are what you weigh against the building blocks you get.

## One feature, three ways

The feature is a small piece of Journa, the clinical note-taker. Given a consultation transcript:

1. Extract a structured record: symptoms, medications (name, dose, frequency, and whether to continue, start or stop) and plan. Validate it. If validation fails, tell the model what was wrong and try once more.
2. Answer one question about the consultation.

The transcript is in `ch13/data/transcript.txt`, 479 words. A patient with asthma has a two-week dry cough; the doctor stops one blood-pressure medicine, starts another, and adds a preventer inhaler. The patient also takes ibuprofen and does not know the strength. The medical content is invented for illustration and is not clinical guidance.

Two files are shared by all three versions and import no framework.

`ch13/schema.py` holds the output shape as plain Pydantic:

```python
class Medication(BaseModel):
    name: str = Field(description="Drug name as said in the consultation")
    dose: str = Field(description=f'Strength per dose, e.g. "10 mg"; "{NOT_STATED}" if nobody said it')
    frequency: str = Field(description=f'How often it is taken; "{NOT_STATED}" if nobody said it')
    status: str = Field(description='"continue", "start" or "stop"')


class Record(BaseModel):
    symptoms: list[str]
    medications: list[Medication]
    plan: list[str]
```

`ch13/prompts.py` holds every prompt as a string with `{placeholders}`:

```python
EXTRACT_PROMPT = """<transcript>
{transcript}
</transcript>

Extract the symptoms, every medication mentioned (with dose, frequency and whether the
patient should continue, start or stop it) and the plan.

Reply with one JSON object and nothing else. It must match this JSON Schema:
{schema}"""

REPAIR_PROMPT = """Your reply did not pass validation:
{error}

Reply again with the complete corrected JSON object and nothing else."""
```

Python's `str.format`, LangChain's `ChatPromptTemplate` and LlamaIndex's `PromptTemplate` all accept this placeholder syntax, so the prompts belong to none of them.

**The model is scripted.** All three versions receive the same three replies in order (`ch13/scripted.py`). The first is a record with one flaw that real models also produce: `"dose": null` for the ibuprofen, where the schema requires a string. The second is the corrected record with `"not stated"`. The third is the answer to the question. A live model would word things differently and might get the record right first time; the scripted replies make the retry path run every time so that you can see what each version does with it. Because the replies are fixed, nothing below measures how well a framework's prompts work. It shows what each version sends.

### Version 1: a thin wrapper

A **thin wrapper** is a small layer of your own code through which every model call passes. `ch13/thin.py` is under 70 lines. Its core:

```python
@dataclass
class Client:
    model: Model
    max_attempts: int = 3
    log: Callable[[str], None] | None = print
    show_prompts: bool = False
    records: list[CallRecord] = field(default_factory=list)

    def call(self, purpose: str, messages: Sequence[Message], system: str = "", max_tokens: int = 4000) -> Reply:
        """One model call. `purpose` names the step, so the log reads as a story."""
        for attempt in range(1, self.max_attempts + 1):
            try:
                reply = self.model.chat(messages, system=system, max_tokens=max_tokens)
            except TRANSPORT_ERRORS as error:
                ...  # log, wait, try again; chapter 14 builds the real policy
            self.records.append(CallRecord(purpose, attempt, reply.model, reply.input_tokens, reply.output_tokens, reply.stop_reason))
            self._say(f"[call {len(self.records)}: {purpose}] model={reply.model} in={reply.input_tokens} "
                      f"out={reply.output_tokens} stop={reply.stop_reason}")
            return reply
```

The feature is written against it in `ch13/plain_version.py`:

```python
def extract(client: Client, transcript: str) -> Record:
    messages = [user(prompts.EXTRACT_PROMPT.format(transcript=transcript, schema=schema_text()))]
    for _ in range(MAX_ATTEMPTS):
        reply = client.call("extract", messages, system=prompts.EXTRACT_SYSTEM)
        try:
            return Record.model_validate_json(reply.text)
        except ValidationError as error:
            # Show the model its own reply and what was wrong with it.
            messages += [assistant(reply), user(prompts.REPAIR_PROMPT.format(error=describe_errors(error)))]
    raise ValueError(f"no valid record after {MAX_ATTEMPTS} attempts")


def answer(client: Client, transcript: str, question: str) -> str:
    prompt = prompts.ANSWER_PROMPT.format(transcript=transcript, question=question)
    return client.call("answer", [user(prompt)], system=prompts.ANSWER_SYSTEM).text
```

```text
$ python -m ch13.plain_version
[call 1: extract] model=scripted in=1095 out=247 stop=end_turn
[call 2: extract] model=scripted in=1382 out=249 stop=end_turn
[call 3: answer] model=scripted in=727 out=35 stop=end_turn

symptoms: ['dry cough for two weeks, worse at night', 'wheeze on climbing stairs']
  continue salbutamol inhaler     two puffs                  when needed
  stop     lisinopril             10 mg                      every morning
  continue ibuprofen              not stated                 occasionally, not every day
  start    losartan               50 mg                      once a day
  start    beclometasone inhaler  100 micrograms, two puffs  twice a day
plan: 5 items

Q: When should the patient seek help before the follow-up appointment?
A: The same day, if they are breathless at rest, if the salbutamol inhaler is not helping, or if they need it more often than every four hours.

3 model calls, 3204 input tokens, 531 output tokens
```

Three calls, each named, each with its token counts. The token figures are the scripted model's rough estimate (four characters per token), so treat them as illustrations. The second call is larger than the first because it carries the whole conversation: the original request, the rejected reply, and the error.

Everything the model received is visible in about twenty lines of code you own. The price is that you wrote those twenty lines, and you will write similar ones for the next feature.

### Version 2: LangChain

`ch13/langchain_version.py` builds the same feature from LangChain's components. The model is `FakeListChatModel`, a fake chat model that ships in `langchain-core` for tests and returns a list of replies in order.

```python
def build(model: FakeListChatModel):
    extract_prompt = ChatPromptTemplate.from_messages(
        [("system", prompts.EXTRACT_SYSTEM), ("human", prompts.EXTRACT_PROMPT)]
    )
    # OutputFixingParser wraps the Pydantic parser: when parsing fails it calls
    # the model again, with a prompt of its own, and parses the new reply.
    parser = OutputFixingParser.from_llm(llm=model, parser=PydanticOutputParser(pydantic_object=Record), max_retries=1)
    extract_chain = extract_prompt | model | parser

    answer_prompt = ChatPromptTemplate.from_messages(
        [("system", prompts.ANSWER_SYSTEM), ("human", prompts.ANSWER_PROMPT)]
    )
    answer_chain = answer_prompt | model | StrOutputParser()
    return extract_chain, answer_chain
```

The `|` operator is how LangChain declares a chain: template, then model, then parser. The object that results has `invoke`, `stream` and `batch` methods, and that uniform surface is a real convenience.

The retry needs a decision. LangChain's documentation on structured output says that chains built with the pipe operator have no built-in retry for parsing failures, and recommends either the model's own `with_structured_output` method, which uses the provider's structured-output or tool-calling feature from chapter 4, or wrapping the parser in `OutputFixingParser`. The fake model has no provider behind it, so this version takes the second route. It is also the more instructive one.

Running it comes in the next section, together with the way to see what it sent.

### Version 3: LlamaIndex

`ch13/llamaindex_version.py` uses LlamaIndex's components. LlamaIndex ships a `MockLLM`, but it either echoes the prompt back or returns the word "text" repeated, so it cannot play scripted replies. The documented extension point is to subclass `CustomLLM`, which the file does in fifteen lines:

```python
class ScriptedLLM(CustomLLM):
    """Returns `responses` in order. LlamaIndex's own MockLLM cannot be scripted."""

    responses: list[str]
    position: int = 0

    @property
    def metadata(self) -> LLMMetadata:
        return LLMMetadata(model_name="scripted")

    @llm_completion_callback()
    def complete(self, prompt: str, formatted: bool = False, **kwargs: Any) -> CompletionResponse:
        text = self.responses[self.position]
        self.position += 1
        return CompletionResponse(text=text)
```

Extraction uses `LLMTextCompletionProgram`, LlamaIndex's component for "prompt in, validated Pydantic object out":

```python
def extract(llm: CustomLLM, transcript: str) -> Record:
    program = LLMTextCompletionProgram.from_defaults(
        output_cls=Record, prompt=chat_template(prompts.EXTRACT_SYSTEM, prompts.EXTRACT_PROMPT), llm=llm
    )
    try:
        return program(transcript=transcript, schema=schema_text())
    except ValidationError as error:
        # The program has no retry, and the rejected reply is gone by the time
        # the exception reaches us, so the second attempt can only carry the error.
        retry = LLMTextCompletionProgram.from_defaults(
            output_cls=Record,
            prompt=chat_template(prompts.EXTRACT_SYSTEM, prompts.EXTRACT_PROMPT + "\n\n" + prompts.REPAIR_PROMPT),
            llm=llm,
        )
        return retry(transcript=transcript, schema=schema_text(), error=describe_errors(error))
```

In the version used here the program calls the model once and parses; when parsing fails it raises Pydantic's `ValidationError` and the model's raw reply is not handed to the caller. So the retry is a hand-written `try`/`except`, and the second attempt can say what was wrong but cannot show the model its previous reply.

The question-answering step uses the idiomatic LlamaIndex route, an index with a query engine:

```python
def answer(llm: CustomLLM, transcript: str, question: str, own_prompt: bool = True) -> str:
    index = SummaryIndex.from_documents([Document(text=transcript)])
    if not own_prompt:
        return str(index.as_query_engine(llm=llm).query(question))
    # The query engine fills {context_str} and {query_str}; map them onto our names.
    template = PromptTemplate(
        prompts.ANSWER_SYSTEM + "\n\n" + prompts.ANSWER_PROMPT,
        template_var_mappings={"context_str": "transcript", "query_str": "question"},
    )
    return str(index.as_query_engine(llm=llm, text_qa_template=template).query(question))
```

A `SummaryIndex` stores the document's chunks in a list and hands all of them to the query engine, so no search is involved. The query engine has a default prompt of its own; passing `text_qa_template` replaces it with ours.

## Reading what was actually sent

Both frameworks have a facility for observing model calls. Use it on day one, before you form any opinion about quality.

**LangChain: a callback handler.** You subclass `BaseCallbackHandler`, implement `on_chat_model_start`, and pass the handler in the `config` of a call. It is invoked for every chat-model request made anywhere inside that call, including requests made by components you did not write.

```python
class PromptLogger(BaseCallbackHandler):
    """Prints every request LangChain makes to a chat model."""

    def on_chat_model_start(self, serialized: dict[str, Any], messages: list[list[BaseMessage]], **kwargs: Any) -> None:
        for request in messages:
            self.calls += 1
            print(f"[call {self.calls}] {len(request)} message(s)")
            for message in request:
                text = str(message.content).replace("\n", " ")
                print(f"    {message.type}: {text[:self.width]!r}... ({len(text)} chars)")
```

```text
$ python -m ch13.langchain_version
[call 1] 2 message(s)
    system: 'You write structured clinical records from consultation transcripts. Record only what was said. Neve'... (130 chars)
    human: '<transcript> DOCTOR: Good morning. What brings you in today? PATIENT: This cough. It has been about '... (4251 chars)
[call 2] 1 message(s)
    human: 'Instructions: -------------- The output should be formatted as a JSON instance that conforms to the '... (3960 chars)
[call 3] 2 message(s)
    system: 'You answer questions about one consultation, for the clinician who ran it.'... (74 chars)
    human: '<transcript> DOCTOR: Good morning. What brings you in today? PATIENT: This cough. It has been about '... (2834 chars)
...
3 model calls
```

Calls 1 and 3 are our prompts. Call 2 is not. It has one message, no system prompt, and begins with text nobody on the team wrote. It comes from `OutputFixingParser`, whose default template in `langchain-classic` 1.1.0 reads:

```text
Instructions:
--------------
{instructions}
--------------
Completion:
--------------
{completion}
--------------

Above, the Completion did not satisfy the constraints given in the Instructions.
Error:
--------------
{error}
--------------

Please try again. Please only respond with an answer that satisfies the constraints laid out in the Instructions:
```

`{instructions}` is filled with the Pydantic parser's own format instructions (LangChain's wording, with its own copy of the schema), `{completion}` with the rejected reply, and `{error}` with the exception text. The transcript is not in it. For our flaw that is enough: turning `null` into a string needs no transcript, though a model that cannot see the consultation has to guess whether the right string is "not stated" or a dose. For a different flaw, such as a medication missing from the list, a fixing call that cannot see the source has nothing to recover the missing fact from. LangChain has a second parser, `RetryWithErrorOutputParser`, whose template does include the original prompt; you choose between them, and you can pass your own template to either.

LangChain also has a global switch, `set_debug(True)` from `langchain_core.globals`, which prints every step's input and output. On the extraction chain alone it printed 118 lines here. It is useful when you do not yet know where to put a handler.

**LlamaIndex: an event handler.** LlamaIndex's instrumentation module fires an event at the start and end of each model call. You subclass `BaseEventHandler` and attach it to the root dispatcher once:

```python
class PromptLogger(BaseEventHandler):
    """Prints the start and the end of every prompt LlamaIndex sends to an LLM."""

    def handle(self, event: BaseEvent, **kwargs: Any) -> None:
        if isinstance(event, LLMCompletionStartEvent):
            self.calls += 1
            text = event.prompt.replace("\n", " ")
            print(f"[call {self.calls}] {len(text)} chars")
            print(f"    starts: {text[:self.head]!r}")
            print(f"    ends:   {text[-self.tail:]!r}")

instrument.get_dispatcher().add_event_handler(PromptLogger())
```

```text
$ python -m ch13.llamaindex_version
[call 1] 5488 chars
    starts: 'system: You write structured clinical records from consultation transcripts. Record only w'
    ends:   '   "type": "array"     }   },   "required": [     "symptoms",     "medications",     "plan"   ],   "title": "Record",   "type": "object" } assistant: '
[call 2] 5647 chars
    starts: 'system: You write structured clinical records from consultation transcripts. Record only w'
    ends:   'pass validation: medications.2.dose: Input should be a valid string  Reply again with the complete corrected JSON object and nothing else. assistant: '
[call 3] 2909 chars
    starts: 'You answer questions about one consultation, for the clinician who ran it.  <transcript> D'
    ends:   'ntences at most. If the transcript does not contain the answer, say so.  Question: When should the patient seek help before the follow-up appointment?'
...
3 model calls
```

Two things here were not in our code. First, the prompt starts with `system:` and ends with `assistant:`. Our `ScriptedLLM` is a completion-style model, so LlamaIndex flattened the chat messages into one string with role labels. A chat-model integration would receive separate messages. Second, call 1 is 5,488 characters where the plain version sent 4,382. The next section finds the difference.

### The three versions side by side

`ch13/compare.py` captures every prompt from all three versions and checks four facts about each:

```text
$ python -m ch13.compare
plain: 3 calls
  call 1   4382 chars   our system prompt: yes   transcript: yes   schema copies: 1   rejected reply: no
  call 2   5531 chars   our system prompt: yes   transcript: yes   schema copies: 1   rejected reply: yes
  call 3   2909 chars   our system prompt: yes   transcript: yes   schema copies: 0   rejected reply: no
langchain: 3 calls
  call 1   4382 chars   our system prompt: yes   transcript: yes   schema copies: 1   rejected reply: no
  call 2   3960 chars   our system prompt: NO    transcript: NO    schema copies: 1   rejected reply: yes
  call 3   2909 chars   our system prompt: yes   transcript: yes   schema copies: 0   rejected reply: no
llamaindex: 3 calls
  call 1   5488 chars   our system prompt: yes   transcript: yes   schema copies: 2   rejected reply: no
  call 2   5647 chars   our system prompt: yes   transcript: yes   schema copies: 2   rejected reply: no
  call 3   2909 chars   our system prompt: yes   transcript: yes   schema copies: 0   rejected reply: no
```

What this shows, for these versions and this way of using them:

- All three make three calls. Calls 1 and 3 of the LangChain version are character-for-character the same as the plain version's. A chain of template, model and parser adds nothing to the prompt.
- LangChain's repair call replaces our system prompt, transcript and repair wording with its own template.
- LlamaIndex's program sends the schema twice. Our shared prompt already contains it, and `LLMTextCompletionProgram` attaches the parser to the prompt, which appends its own format instructions and schema to the system message. Idiomatic LlamaIndex code would leave the schema out of the prompt and let the program add it. Either way, one of the two parties has to know what the other is doing, and the only way to check is to look at what was sent.
- LlamaIndex's repair call does not contain the rejected reply, for the reason given above.
- For the answer step, with our template passed in, all three send the same 2,909 characters. Without it (`own_prompt=False`) the query engine uses its default, which begins "Context information is below." and ends "Given the context information and not prior knowledge, answer the query."

None of these is a defect. Each is a reasonable default chosen by someone who did not know your task. The plain version has defaults too; they are just written in your own file.

## Case: Journa's five-call prototype

Journa's team inherits a prototype from a contractor. It produces records from transcripts and mostly works. Two things bother them. The provider dashboard shows five requests for every consultation processed, where they expected one. And a clinician reviewing output reports a record that lists lisinopril as "continue" when the doctor had stopped it.

Nobody on the team can explain either from the code, which is short (`ch13/case_prototype.py`):

```python
def build_engine(llm: ScriptedLLM):
    """What the prototype's author wrote. Each setting looks harmless on its own."""
    splitter = SentenceSplitter(chunk_size=160, chunk_overlap=20)  # sized for search over many documents
    index = SummaryIndex.from_documents([Document(text=TRANSCRIPT)], transformations=[splitter])
    return index.as_query_engine(llm=llm, response_mode="refine")
```

The approach is the one this chapter recommends: attach an event handler and read what is sent.

```text
$ python -m ch13.case_prototype
[call 1] ~203 tokens  'Context information is below.'
[call 2] ~312 tokens  'The original query is as follows: Extract the symptoms, medi'
[call 3] ~359 tokens  'The original query is as follows: Extract the symptoms, medi'
[call 4] ~338 tokens  'The original query is as follows: Extract the symptoms, medi'
[call 5] ~441 tokens  'The original query is as follows: Extract the symptoms, medi'
5 model calls, ~1653 input tokens, ~666 output tokens

last lines of call 2:
    Given the new context, refine the original answer to better answer the query. If the context isn't useful, return the original answer.
    Refined Answer: 

medications in the final record:
  continue salbutamol inhaler
  continue lisinopril
  continue ibuprofen
  start    losartan
  start    beclometasone inhaler
```

Now the five calls have an explanation with two parts.

The splitter cuts the transcript into chunks of 160 tokens, a size suited to search over many documents, where small chunks make matches precise. This 479-word transcript becomes five chunks.

The response mode is `refine`. LlamaIndex's documentation describes it: answer from the first chunk, then make a separate model call for each further chunk, asking the model to refine the existing answer in the light of the new text. Five chunks, five calls. The first uses the default question-answering template and the other four use a default refine template. None of the team's own instructions appear in any of the five. The documented default mode, `compact`, packs as many chunks as fit into each prompt; with the same five chunks it made one call when run here.

The wrong status is the scripted part of this case, so read it as an illustration of a risk and not as a measurement. The sentence "stop the lisinopril and take losartan instead" falls in chunk 4. By then the running answer already lists lisinopril as a current medication, and the instruction is to refine an existing answer, returning it unchanged if the new context is not useful. The script has the model add losartan and leave the lisinopril entry alone. A live model may or may not make this mistake. The structural point holds regardless: no single call ever sees the whole consultation, so any fact that depends on two distant parts of the conversation depends on the model carrying it correctly through a chain of rewrites.

The numbers, on the scripted model's token estimate:

| | Calls | Input tokens | Output tokens |
|---|---|---|---|
| Prototype (refine over 5 chunks) | 5 | ~1,653 | ~666 |
| One call with the whole transcript (plain version, call 1) | 1 | ~1,095 | ~247 |

Input cost is similar, because each small prompt is cheap. The differences that matter are the five sequential round trips, which multiply latency; the record being written out five times, which nearly triples output tokens; and the quality risk. A 479-word transcript fits comfortably in one prompt, as chapter 6 would tell you, so there was never a reason to split it.

The outcome: the team replaces the query engine with a single extraction call, using their own prompt and schema from the shared files and a validation retry. They keep LlamaIndex's sentence splitter for the one case that needs it, recordings long enough to exceed their context budget. One call per consultation, two when a repair is needed, and every prompt is in their repository.

The same class of surprise exists everywhere. The LangChain version above made a call with a prompt the team did not write. A hand-written retry loop that nobody logs can do the same. The contractor's mistake was shipping code whose model calls nobody had looked at, and choosing LlamaIndex had little to do with it.

## A thin wrapper of your own

Whether or not you adopt a framework, put one small layer of your own between your features and whatever calls the model. What belongs in it:

- **One model interface.** A single function or class that every call goes through, with your own message and reply types. This is your model-neutral interface, sized to the features you use.
- **Retries and timeouts for failures of the call itself**: rate limits, overload, network errors. Chapter 14 builds this properly.
- **One log line per call**: which step, which model, tokens in and out, stop reason, duration. The `purpose` argument in `thin.py` is the cheapest useful thing in this chapter. It makes "why did this request make five calls" a question the log answers.
- **Usage accounting**: totals per request, per user, per feature, so that the cost arithmetic of chapter 8 has data.

What does not belong in it:

- **Prompts.** They live in their own files, versioned and reviewed (chapter 3).
- **Parsing and validation.** They belong to the feature, next to the schema.
- **Orchestration.** The order of steps is ordinary control flow in the feature's code.
- **Anything a second feature has not asked for yet.** The failure mode of a home-grown wrapper is that it grows into a private framework with one maintainer and no documentation. If you find yourself adding plugin systems and template languages, adopt a real framework: it will be better tested than yours.

A wrapper like this also gives you a seam for testing. Every offline example in this book works because the scripted model can stand in at that one point.

## Deciding by team and task

There is no general answer, so decide on specifics.

**Reasons to stay with an SDK and a thin wrapper.** The feature is one to three model calls with prompts you care about. Latency and cost matter and you need to account for every call. You use recent provider features (prompt caching, citations, structured outputs), which an SDK exposes first and a framework exposes later or in its own shape. The team is small and wants the whole path in code it can read.

**Reasons to adopt a framework.** You need many integrations: a dozen document sources, a vector store, a tracing tool. The loaders and connectors are the strongest argument for both frameworks. You are building retrieval or agents and want a tested implementation of the standard patterns to start from (Books 3 and 4). You must support several model providers at once and prefer a maintained translation layer to your own. The team already knows the framework.

**Questions to ask in a design review.** Can we print every prompt this request sends, today? How many model calls does one request make, and who decided that number? Which parts of this pipeline would we have to rewrite to change provider, and which to drop the framework? What version are we pinned to, and what did the last upgrade break?

For choosing between the two frameworks, the only observations this chapter can offer are the ones above: in this feature LangChain's chain syntax added nothing to our prompts and its fixing parser substituted its own; LlamaIndex's program added format instructions to ours and its query engine brought default templates and response modes. Both let us replace their prompts with ours. Which has the integrations you need is a question for their documentation on the day you decide.

### Adopting one piece

You do not have to take the whole thing. Both frameworks are split into packages, and many components work alone. `ch13/solutions/ex4_one_piece.py` uses LlamaIndex's `SentenceSplitter` and nothing else: no index, no query engine, no LLM class. The splitter returns a list of strings and plain code decides what happens next.

Pieces that are commonly worth taking alone: document loaders and splitters, a fake model for tests, a tracing integration, a connector to a store you already use. Pieces that pull the rest in after them: anything that owns the control flow, such as agents and query engines.

### Keeping the exit open

Three habits keep a framework replaceable.

1. **Prompts and schemas live outside it**, as plain strings and plain Pydantic models, the way `prompts.py` and `schema.py` do here. All three versions imported the same two files. Had the prompts been written as framework template objects with framework variable names, moving would mean rewriting them, and rewritten prompts need re-testing.
2. **Features depend on your interface**, and the framework is called from behind it. Then the framework is an implementation detail of one module.
3. **Your tests check behaviour** (this transcript gives this record), so they still pass, or usefully fail, after the plumbing changes.

## Tool walkthrough: LangChain and LlamaIndex

Both were installed and run for this book, offline, in the versions listed at the start of the chapter. The code above is the walkthrough; this section collects what you need to reproduce it and what was checked.

To run it:

```text
$ python -m venv .venv && source .venv/bin/activate
$ pip install pytest pydantic -r ch13/requirements.txt
$ python -m ch13.langchain_version
$ python -m ch13.llamaindex_version
$ python -m ch13.compare
```

Documentation checked on 1 and 11 December 2026:

- LangChain structured output, including the statement that pipe-operator chains have no built-in parsing retry, `OutputFixingParser` and its move to `langchain-classic`: `https://docs.langchain.com/oss/python/langchain/structured-output`
- LangChain models, including `invoke`, `with_structured_output` and passing callbacks through `config`: `https://docs.langchain.com/oss/python/langchain/models`
- LangChain `GenericFakeChatModel` reference, which lives in the same module as the `FakeListChatModel` used here: `https://reference.langchain.com/python/langchain-core/language_models/fake_chat_models/GenericFakeChatModel`
- LlamaIndex custom LLMs (`CustomLLM`, `llm_completion_callback`): `https://developers.llamaindex.ai/python/framework/module_guides/models/llms/usage_custom/`
- LlamaIndex `LLMTextCompletionProgram`: `https://developers.llamaindex.ai/python/examples/output_parsing/llm_program/`
- LlamaIndex instrumentation (`BaseEventHandler`, `get_dispatcher`): `https://developers.llamaindex.ai/python/framework/module_guides/observability/instrumentation/`
- LlamaIndex response modes: `https://developers.llamaindex.ai/python/framework/module_guides/deploying/query_engine/response_modes/`
- LlamaIndex prompt usage (`text_qa_template`, `template_var_mappings`, `get_prompts`): `https://developers.llamaindex.ai/python/framework/module_guides/models/prompts/usage_pattern/`

Three details were confirmed from the installed packages' source and by running them, because the pages reached did not show them: the signature of LangChain's `on_chat_model_start`, the `set_debug` function, and LlamaIndex's `LLMCompletionStartEvent` (the instrumentation page lists only the chat events).

What was not run: either framework against a real provider. To do that you replace the fake model with a provider integration package, such as `langchain-anthropic` or `llama-index-llms-anthropic`, and supply an API key through the environment. With a real chat model, LangChain's `with_structured_output` becomes available and is the route its documentation recommends over output parsers.

How this maps to the plain version: LangChain's `ChatPromptTemplate` and LlamaIndex's `PromptTemplate` replace `str.format`; their Pydantic parsers replace `Record.model_validate_json`; the `|` chain and the program replace three lines of sequencing; the callback handler and the event handler replace the log line in `thin.py`. What they add is the uniform run, stream and batch surface, the integrations, and the hooks that tracing tools plug into. Alternatives in the same space include Haystack and, for typed structured output specifically, Instructor or Pydantic AI.

## Common mistakes

- **Never looking at what is sent.** Adopting a component from a tutorial and judging it only by its output. Attach a handler and read the prompts once, for every pipeline.
- **Counting calls by counting lines of your code.** One line can make five calls. Count at the model boundary.
- **Stacking retries.** The SDK retries, the framework component retries, and your own loop retries, each unaware of the others. Chapter 14 shows what that multiplies to.
- **Settings copied from a different task.** A chunk size or response mode chosen for search over thousands of documents, applied to a single short document.
- **Prompts written in framework classes only.** When the framework's template format or package layout changes, your prompts change with it.
- **Upgrading without pinning.** An unpinned `pip install` on a new machine brings a different major version, and imports fail or defaults differ.
- **Building a private framework.** A wrapper that grows chains, plugin registries and its own template language has the costs of a framework with none of the community.
- **Rejecting frameworks on principle.** Hand-writing loaders for ten file formats when a maintained one exists is the same mistake in the other direction.

## Summary

Provider SDKs give you typed calls, streaming, retries, timeouts and helpers for structured output. Frameworks add a model-neutral interface, templates, parsers, loaders, chains, integrations and tracing hooks, and in exchange put their own decisions between you and the prompt. The same Journa feature written three ways made three model calls each time, but the calls differed: LangChain's fixing parser sent its own prompt without the transcript, and LlamaIndex's program sent the schema twice and could not show the model its rejected reply. Those differences were invisible until a callback handler and an event handler printed what was sent. The inherited prototype's five calls came from two harmless-looking settings. Whatever you choose, route every call through one thin layer that names and logs it, keep prompts and schemas in plain files, and adopt framework pieces where they save real work.

## Terms introduced

- **framework**: a library that sits between your code and the provider SDK and supplies ready-made building blocks for prompts, parsing, documents and multi-step pipelines.
- **abstraction**: a simpler interface placed over something more detailed, which hides part of what happens underneath.
- **chain**: a fixed sequence of steps, such as template, model call and parser, where each step's output is the next step's input.
- **output parser**: a component that turns a model's text reply into a Python value and usually supplies the format instructions for the prompt.
- **document loader**: a component that reads a source such as a PDF or web page and returns its text and metadata in a standard shape.
- **thin wrapper**: a small layer of your own code that every model call passes through, holding the model interface, retries, logging and usage accounting.
- **vendor lock-in**: dependence on one supplier's interfaces that makes moving to another expensive.
- **model-neutral interface**: one way of calling a model that works the same across providers, with translation to each provider's API done underneath.

## Interview questions

**1. What does a framework like LangChain or LlamaIndex give you that the provider SDK does not?**
The SDK covers a single call well: typed requests, streaming, retries, timeouts, structured-output helpers. A framework adds things above the call: one interface across providers, prompt templates, output parsers, document loaders and splitters, a way to compose steps into chains, connectors to stores and tracing tools, and hooks for observing every step. The largest practical gain is usually the integrations.

**2. What are the costs?**
Indirection: the prompt the model receives is assembled by the framework and may include text you did not write. Hidden calls: some components call the model themselves. Version churn: packages are reorganised and defaults change. Harder debugging through generic layers. And lock-in to the framework's own classes in place of lock-in to a provider.

**3. A request to your service makes five model calls and nobody knows why. How do you find out?**
Capture at the model boundary. In LangChain, pass a callback handler implementing `on_chat_model_start`; in LlamaIndex, attach an event handler to the dispatcher; in plain code, log in the wrapper. Print every prompt and count. Then map each call to the component that made it and to the setting responsible, for example a refine-style response mode making one call per chunk, or a fixing parser making a repair call. Then decide which calls the task needs.

**4. What would you put in a thin wrapper around a model SDK, and what would you keep out?**
In: one call interface with my own message and reply types, retries and timeouts for transport failures, one structured log line per call with a step name, and usage accounting. Out: prompts, parsing and validation, and the order of steps, which belong to the feature. I would also keep out anything speculative, because a wrapper that keeps growing becomes an undocumented private framework.

**5. When would you choose a framework, and when would you not?**
I would choose one when the work is mostly integration: many document sources, a vector store, tracing, several providers, or standard retrieval and agent patterns I want a tested starting point for. I would stay on the SDK when the feature is a few calls whose prompts I need to control exactly, when I need new provider features promptly, or when cost and latency require accounting for every call. The two can be mixed: a loader from a framework, my own code for the calls.

**6. How do you keep the option of leaving a framework?**
Keep prompts as plain strings and schemas as plain Pydantic models in their own files. Have features call my own interface, with the framework behind it in one module. Write tests against behaviour, so they survive a change of plumbing. Pin versions so that leaving, or upgrading, is a decision and not an accident.

**7. A framework's output-fixing component repaired a malformed reply. What would you check before relying on it?**
What it sent. Whether the repair prompt includes the original input or only the bad reply and the error, because without the input it can fix syntax but cannot recover missing facts, and may invent them. Whether my system prompt was included. How many extra calls it can make, and whether those calls show up in my logs and cost accounting.

**8. Does a model-neutral interface remove provider lock-in?**
Partly. It removes the mechanical part: field names and message shapes. It does not make models interchangeable. Prompts tuned on one model behave differently on another, provider-specific features such as caching or citations sit outside the common interface, and every switch needs a re-run of the test set. It also moves dependence to the framework that supplies the interface.

## Exercises

Solutions are in `code/ch13/solutions/`.

1. **A call budget.** Extend the thin wrapper so that a request that tries to make more than N model calls raises an error naming the step. Run the feature with a budget of 3 and of 2, then raise `MAX_ATTEMPTS` to 6 with a model that never produces a valid record and confirm that a budget of 4 stops it. Solution: `ex1_call_budget.py`.
2. **Your own retry in LangChain.** Keep LangChain's template, fake model and Pydantic parser, and replace `OutputFixingParser` with a loop that sends the shared `REPAIR_PROMPT`. Use the capture handler from `compare.py` to confirm that the second call now contains the system prompt and the transcript. Solution: `ex2_langchain_own_retry.py`.
3. **List the hidden prompts.** For a LlamaIndex query engine in `refine` mode, print the name and first lines of every prompt it will use, without making a model call. Note that there are different defaults for completion and chat models. Solution: `ex3_llamaindex_default_prompts.py`.
4. **Adopt one piece.** Use only LlamaIndex's `SentenceSplitter` to cut a transcript six times the length of the sample into chunks of about 1,000 tokens, and print each chunk's size and boundaries. No index, no query engine, no LLM class. Solution: `ex4_one_piece.py`.
