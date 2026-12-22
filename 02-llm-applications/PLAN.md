# Book 2: LLM Applications and Context Engineering — chapter plan

Title: **LLM Applications and Context Engineering: Building Reliable Features on Model APIs**. Read `/Users/aishwaryabhargava/ai/books/SERIES-STYLE.md` first; this file adds what is specific to this book.

The book takes a software engineer who has never called a language model to the point where they can design, build and ship a reliable LLM feature, and explain its design in an interview. It is the first LLM book in the series' reading order, so it assumes nothing about AI.

Scope boundaries, so the book does not duplicate the others: retrieval and search belong to Book 3 (explain RAG in a paragraph when you need it); agents belong to Book 4 (chapter 5 stops at one tool round trip and a short loop); evaluation belongs to Book 5 (use small test sets and say where the depth is); production operations belong to Book 6.

## Shared code (read it; do not modify it)

In `/Users/aishwaryabhargava/ai/books/02-llm-applications/code/`:

- `common/llm.py`: the model interface. `model.chat(messages, system=, tools=)` and the shortcut `model.complete(prompt, system=)` return a `Reply` with `text`, `tool_calls`, `input_tokens`, `output_tokens`, `cached_tokens` and `stop_reason`. `model.stream(messages, ...)` yields text chunks and leaves the full reply in `model.last_reply`. `ScriptedModel` is the offline model: give it a list of `(substring, response)` rules, a policy function `(messages, system, tools) -> response`, or use `ScriptedModel.replay([...])`. A response is a string, a `ToolCall` (build with `call("name", arg=...)`), a list of tool calls, or a `Reply` (use a `Reply` to script a `stop_reason`, token counts or cached tokens). `get_model(scripted)` switches to a real model when `AIBOOK_LIVE=1`. `estimate_tokens(text)` is a rough count.
- `smoke_test.py`: shows it working.

When your chapter needs behaviour the shared model lacks (simulated latency, failures, rate limits, prices), build a small wrapper or subclass in your own folder.

Scripted models: script realistic replies, including the flaws your chapter is about (invalid JSON, a made-up fact, a truncated answer). Say once in the chapter that the model is scripted and what a live model would do differently.

## Tools for this book

The OpenAI, Anthropic and Gemini SDKs; Pydantic; LangChain and LlamaIndex shown as optional layers; Hugging Face. Each chapter is assigned one. Prices, context-window sizes, model names and rate limits change: quote them only from the provider's documentation, with the date, and write the surrounding text so it stays true when the numbers change.

## Chapters

For each: the sub-topics that must be covered, the case, the tool walkthrough, and the terms the chapter is first to define.

### 1. How LLMs work, for builders (`01-how-llms-work.md`)
- Sub-topics: what a language model does (predicts the next token, repeatedly); tokens and tokenisation, and why you count in tokens; the context window; where the knowledge comes from (training, a cutoff date) and what the model therefore cannot know; sampling: probabilities, temperature, top-p, and why the same prompt gives different outputs; why models state false things fluently; model families and tiers at the level of "large and slow versus small and fast"; reasoning (thinking) models in a paragraph; what a model is not (no memory between calls, no access to your data, no actions) and how each later chapter supplies what is missing.
- Case: Helpline's team runs the same question 20 times and gets several different answers; explain every difference from the mechanics.
- Tool: Hugging Face: a tokenizer, and a small open model run locally to print the next-token probabilities and sample with different temperatures (run it if the model downloads here; otherwise write from the documentation and say so).
- Terms: LLM, token, tokenisation, context window, next-token prediction, training cutoff, sampling, temperature, top-p, non-determinism, hallucination, reasoning model, model tier.

### 2. Your first calls (`02-first-calls.md`)
- Sub-topics: the request (model, messages, system prompt, max output tokens, sampling parameters) and the response (content, stop reason, usage); roles; the API is stateless, so a conversation is a list you resend; stop reasons and what to do for each; streaming and why user-facing features use it; API keys and where they live; the errors you will meet first (authentication, rate limit, overloaded, invalid request, context too long); counting cost from usage; writing a thin function of your own around the SDK.
- Case: Helpline answers one question about shipping, first without a system prompt, then with the policy in the system prompt.
- Tool: the Anthropic Python SDK as the main walkthrough, then the same call with the OpenAI SDK and the Google Gen AI SDK side by side, with a table mapping the field names.
- Terms: API call, message, role, system prompt, user message, assistant message, max output tokens, stop reason, usage, streaming, stateless API, API key, rate limit.

### 3. Prompt design (`03-prompt-design.md`)
- Sub-topics: a prompt is a specification read by something with no context but what you give it; the parts (role and goal, context, instructions, examples, input, output format); being specific and explaining the reason behind a rule; examples (few-shot) and how they over-steer; separating instructions from data with delimiters or tags; asking for the output shape; giving the model room to reason before answering; positive instructions over prohibitions; prompts as code (templates, variables, version control, review); iterating against a small fixed test set instead of one example; reading failures to find what the prompt left out; when a prompt change cannot fix the problem; differences between model generations (newer models follow instructions more literally, so shouting is counter-productive).
- Case: Helpline's refund-question prompt goes through four versions; each is run on the same 12 questions and the pass count is shown.
- Tool: Langfuse prompt management: versioned prompts fetched at runtime, with labels for production and staging.
- Terms: prompt design, instruction, few-shot example, zero-shot, delimiter, prompt template, prompt version, test set (prompt), over-steering.

### 4. Structured outputs and extraction (`04-structured-outputs.md`)
- Sub-topics: why code needs structured output; JSON and JSON Schema from zero; asking for JSON in the prompt and how it fails (prose around it, missing fields, wrong types, invented values); defining the shape with Pydantic; validating and the repair loop (send the error back, retry, cap attempts); provider structured outputs (constrained decoding guarantees the shape, not the truth); schema design that helps the model (clear field names and descriptions, enums, optional versus required, a place for "not stated"); extraction: evidence quotes per field, normalising units and dates in code, long inputs; classification as a one-field structured output; checking extraction with field-level accuracy on a small labelled set.
- Case: Journa turns a consultation transcript into a structured record (symptoms, medications with dose and frequency, plan); it invents a dose that was never said. Add evidence quotes and a "not stated" value.
- Tool: Pydantic with a provider's structured-outputs feature (show Anthropic, mention the OpenAI equivalent); name Instructor as an alternative.
- Terms: structured output, JSON, JSON Schema, schema validation, Pydantic model, repair loop, constrained decoding, extraction, enum, evidence quote, field-level accuracy.

### 5. Tool calling basics (`05-tool-calling.md`)
- Sub-topics: the model cannot do anything but write text, so it writes a request for your code to run; a tool definition (name, description, input schema); the round trip (request with tools, the model's tool call, your code runs it, you send the result, the model answers); tool choice (auto, required, a specific tool, none); several calls in one turn; validating arguments before running; returning errors as results; tool calling versus structured outputs (one is for acting, one is for answering in a shape); a minimal loop of a few turns; security in one section (the model's arguments are untrusted input); where agents begin (Book 4).
- Case: Helpline answers "where is my order A-1001?" by calling an order-lookup function, and handles an order id that does not exist.
- Tool: OpenAI function calling with the Responses API; a table mapping it to the Anthropic and Gemini shapes.
- Terms: tool, tool definition, tool call, tool result, tool choice, parallel tool calls, function calling.

### 6. Context engineering (`06-context-engineering.md`)
- Sub-topics: the context window is everything the model knows about your task, and it is a budget; what competes for it (instructions, examples, documents, conversation history, tool results, the output); counting tokens before you send; ordering (long documents first, instructions and the question after them; put what matters where the model attends to it); quality drops as the window fills (context rot, lost in the middle); selecting (only the relevant sections), compressing (summaries, extracted quotes) and structuring (labelled documents with sources); asking the model to quote the relevant passages before answering; long context versus retrieval, and using both; a short self-contained explanation of RAG pointing to Book 3; prompt layout that stays cacheable (stable content first); measuring whether a context change helped.
- Case: Lexa answers questions over a 90-page contract: the whole contract in the window gives slow, costly and sometimes wrong answers; select and structure the context and compare.
- Tool: the Anthropic API's token counting and document inputs (PDF and text document blocks).
- Terms: context engineering, context budget, token counting, context rot, lost in the middle, context selection, context compression, RAG, long-context prompting.

### 7. Managing long conversations (`07-long-conversations.md`)
- Sub-topics: every turn re-sends the history, so cost and latency grow with length; what happens at the context limit; trimming (drop the oldest turns, keep the system prompt and pinned facts); sliding windows by tokens, not by message count; summarising older turns and what a summary loses; a running memory note of facts and decisions; keeping tool-call and tool-result pairs intact when trimming; storing conversations (your database is the source of truth); resuming a conversation later; provider-managed conversation state and automatic compaction, and what you give up by using them; interaction with prompt caching (editing early history breaks the cache); per-user memory across conversations in a short section pointing to Book 4.
- Case: a Helpline chat reaches 60 turns; the assistant forgets the order number given in turn 3 after naive trimming. Fix it with pinned facts and a summary.
- Tool: the OpenAI Responses API's stored conversation state, compared with managing the list yourself; mention Anthropic's compaction as the equivalent idea.
- Terms: conversation history, turn, trimming, sliding window, conversation summary, pinned fact, memory note, compaction, conversation state.

### 8. Prompt caching, batching and token budgets (`08-caching-batching-budgets.md`)
- Sub-topics: what you pay for (input, output, cached input) and how to compute a request's cost from usage; prompt caching: the provider stores the processed prefix of a prompt and charges less to reuse it; exact-prefix matching and what breaks it (a timestamp at the top, reordered tools, an edited early message); cache lifetime; explicit cache breakpoints versus automatic caching; laying out a prompt for caching (stable first, variable last); reading cache hits from usage and the break-even arithmetic; latency benefits; batch APIs for work nobody is waiting on (lower price, results later); token budgets: capping output, budgeting input per feature, per-user and per-tenant limits; estimating a feature's monthly cost before building it; response caching (exact and semantic) in a short section, with its risks, pointing to Book 6.
- Case: Kvartal's Q&A sends the same 30,000-token filing with every question; restructure the prompt for caching and move the nightly summaries to a batch job. Show the cost before and after as the book's illustration, computed from documented prices with the date.
- Tool: Anthropic prompt caching and the Message Batches API; note how OpenAI's automatic caching differs.
- Terms: input tokens, output tokens, cached tokens, prompt caching, cache prefix, cache breakpoint, cache hit, cache write, time to live, batch API, token budget, semantic cache.

### 9. Choosing a model per task (`09-choosing-models.md`)
- Sub-topics: the dimensions (capability, price, speed, context size, modalities, where it is hosted, data terms); model tiers and what each is good for; start with the most capable model to learn whether the task is possible, then try cheaper ones against a test set; reasoning effort as a second dial; why public benchmarks rarely settle your choice; routing: a rule or a small classifier sends easy requests to a small model; cascades (try small, escalate when unsure) and how to detect "unsure"; fallbacks across providers; open-weight models as an option and what running them involves, in a section pointing to Book 7; pinning model versions and planning for deprecation; a decision table by task type.
- Case: Helpline uses one large model for everything; classify ticket intent with a small model, keep the large one for hard cases, and show quality, cost and latency for each option on a fixed test set (scripted figures, labelled as illustration).
- Tool: the Hugging Face Hub and Inference Providers: reading a model card and calling an open model through one API.
- Terms: model selection, capability, model tier, routing, cascade, fallback, open-weight model, model version pinning, deprecation, benchmark.

### 10. Grounding and hallucination control (`10-grounding.md`)
- Sub-topics: why models state things that are not true (they generate plausible text; nothing checks it); grounding: give the model the source and require the answer to come from it; instructions that help (answer only from the documents, quote first, say when the answer is not there); permission to say "I don't know" and abstaining; citations: asking for them, provider citation features, and verifying in code that each quote exists in the source; checking numbers, names and dates against the source; grounding with search in a paragraph; a second-pass check (a verifier call) and its limits; what grounding does not fix (a wrong or outdated source, a question the source cannot answer); measuring the rate of unsupported claims on a small set; designing the user interface so that sources are visible.
- Case: Lexa cites a clause that does not exist in the contract. Add quote-first answering, code that verifies every citation, and an abstain path; show the before-and-after on 15 questions.
- Tool: the Anthropic API's citations feature; mention Gemini's grounding with search as a different kind of grounding.
- Terms: grounding, hallucination, unsupported claim, citation, quote verification, abstention, verifier.

### 11. Multimodal inputs (`11-multimodal.md`)
- Sub-topics: what multimodal means (the same model reads images, documents and audio as well as text); images: how they are sent, what they cost in tokens, resolution, what models read well and badly (dense tables, small text, handwriting); documents: PDFs as text, as page images, or both, and when to parse first; audio: transcribing first versus giving the model audio directly; speech-to-text basics (word error rate, speaker separation, timestamps, domain vocabulary); the pipeline shape for audio (capture, transcribe, correct, extract); errors that compound across stages; privacy of recordings; latency for live voice in a short section (streaming transcription, turn-taking) without building a voice agent; testing with realistic, messy inputs.
- Case: Journa's audio pipeline: a 12-minute consultation recording becomes a transcript, then a structured record; a misheard drug name propagates into the record. Add a vocabulary hint and a confirmation step.
- Tool: the Google Gen AI SDK (Gemini) for audio and image understanding; mention a dedicated speech-to-text API as the alternative for the first stage.
- Terms: multimodal, vision input, image tokens, OCR, speech-to-text, transcription, word error rate, speaker diarisation, native audio input.

### 12. When not to use an LLM (`12-when-not-to-use-an-llm.md`)
- Sub-topics: what an LLM call costs you besides money (latency, variance, a dependency, harder testing); problems with a known exact answer (parsing, arithmetic, lookups, validation) belong in code; rules and regular expressions; keyword and database search for finding things; a classical classifier for high-volume, stable categories; embeddings plus a simple classifier in a paragraph; how to decide (volume, required accuracy, how often the task changes, cost of an error, whether labels exist); hybrids: the model handles the rare hard cases, the model labels data to train a small classifier, code checks the model's output; the opposite mistake (weeks spent on rules that a prompt would have covered); keeping the choice reversible behind one interface.
- Case: Helpline routes 40,000 tickets a day into eight categories with an LLM call each; replace it with a trained classifier for the clear cases and keep the model for the uncertain ones. Compare accuracy, latency and cost.
- Tool: scikit-learn (TF-IDF features and logistic regression), run locally.
- Terms: rule-based system, regular expression, classifier, training data, label, feature, confidence threshold, hybrid system, LLM-labelled data.

### 13. Frameworks or your own code (`13-frameworks.md`)
- Sub-topics: what the provider SDKs already give you; what a framework adds (model-neutral interfaces, prompt templates, output parsers, document loaders, chains and pipelines, integrations, tracing hooks); what it costs (indirection between you and the prompt, hidden prompts and retries, version churn, harder debugging); the same feature (structured extraction with a retry, then a short question-answering step) written three ways: thin wrapper over an SDK, LangChain, LlamaIndex; how to read what a framework actually sent to the model; a thin wrapper of your own: what belongs in it (one model interface, retries, logging, usage accounting) and what does not; deciding by team and task; adopting one piece of a framework without the rest; keeping prompts and schemas outside the framework so you can leave.
- Case: Journa's team inherits a prototype built on a framework and cannot explain why one request makes five model calls.
- Tool: LangChain and LlamaIndex, both; run them locally with their fake or mock models where they provide one.
- Terms: framework, abstraction, chain, output parser, document loader, thin wrapper, vendor lock-in, model-neutral interface.

### 14. Failure modes and defensive design (`14-failure-modes.md`)
- Sub-topics: the ways a model call fails: no response (timeout, network), refused by the service (rate limit, overloaded, authentication), refused by the model (a refusal stop reason or a safety filter), cut off (the output limit), wrong shape (invalid output), wrong content (plausible and false), slow; timeouts chosen on purpose; retries with exponential backoff and jitter, and which errors are retryable; honouring rate-limit headers; the retry budget and retry storms; idempotency when a call has side effects; fallbacks to another model or provider and what must be re-tested when you use one; circuit breakers; validating output before using it; streaming that fails halfway; graceful degradation and what the user sees; untrusted input and prompt injection in one section pointing to Book 8; logging enough to debug; testing failures by injecting them.
- Case: a provider outage takes down Helpline's chat for 40 minutes; add timeouts, retries, a fallback model and a degraded mode, and replay the outage against the new design with a fault-injecting model.
- Tool: the built-in retry and timeout settings of the Anthropic and OpenAI SDKs; name tenacity as a general retry library.
- Terms: timeout, retry, exponential backoff, jitter, retryable error, rate-limit error, fallback, circuit breaker, graceful degradation, refusal, truncation, fault injection.

### 15. Capstone: ship an extraction and Q&A feature end to end (`15-capstone.md`)
- Build one Lexa feature that brings the book together: given a contract, extract the key terms into a validated structure with evidence quotes, and answer questions about it with verified citations and an abstain path. Include a prompt kept as a versioned template, a context layout that is cacheable, a model choice justified against a small test set, token and cost accounting, timeouts, retries and a fallback, and a test suite that runs offline.
- Self-contained: other chapters are being written at the same time, so build on `common/llm.py` only and re-implement the pieces you need in `code/ch15/`.
- Tool: FastAPI*: wrap the feature in a small HTTP service with a streaming endpoint (server-sent events); run it locally with the scripted model.
- May be up to 6,500 words.
- Terms: no new technical terms required; define any you add.
