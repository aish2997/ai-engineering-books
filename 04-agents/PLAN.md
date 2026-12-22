# Book 4: Agents — chapter plan

Title: **Agents: Building Systems Where the Model Takes the Steps**. Read `/Users/aishwaryabhargava/ai/books/SERIES-STYLE.md` first; this file adds what is specific to this book.

The book takes a software engineer who has never built with language models to the point where they can design, build and run a production agent, and defend that design in an interview. It does not assume the reader has read Book 2 (LLM applications): chapters 1 and 2 explain models, prompts, tokens, context windows and tool calling from zero.

## Shared code (read it; do not modify it)

In `/Users/aishwaryabhargava/ai/books/04-agents/code/`:

- `common/llm.py`: the model interface. `model.chat(messages, system=, tools=)` returns a `Reply` with `text`, `tool_calls`, token counts and `stop_reason`. `ScriptedModel` is the offline model: give it a policy function `(messages, system, tools) -> response`, a list of `(substring, response)` rules, or use `ScriptedModel.replay([...])`. A response is a string, a `ToolCall` (build with `call("name", arg=...)`), a list of tool calls, or a `Reply`. `get_model(scripted)` switches to a real model when `AIBOOK_LIVE=1`. Message helpers: `user`, `assistant`, `tool_result`.
- `agentkit/core.py`: `Tool`, the `@tool` decorator (schema from type hints), `ToolError`, `execute`, `run_agent(model, tools, task, system=, max_steps=, messages=, on_step=)`, `Run`, `Step`, `print_run`. Chapter 2 builds this file up in the text; later chapters import it and add to it in their own folders (wrap or re-implement the loop locally when you need to change it).
- `worlds/helpline.py`: `HelplineWorld` (ten orders, policy, fault injection), its seven tools via `world.tools()`, `SYSTEM_PROMPT`, policy constants. Use it for every Helpline example so that orders and prices match across chapters.
- `smoke_test.py`: shows them working together.

There is no shared Buildr, Lexa, Journa or Kvartal code: build what your chapter needs in your own folder.

Scripted agents: write the policy function so the agent behaves plausibly, including the mistakes your chapter is about (wrong tool, bad argument, forgotten step, runaway loop). Say once in the chapter that the model is scripted and what a live model would do differently.

## Tools for this book

Provider tool-calling APIs, MCP, LangGraph, Pydantic AI, Google ADK*, Microsoft Agent Framework*, Temporal, Modal sandboxes; Mastra and CrewAI discussed. (* = not named in the Swedish job postings; an editorial choice.) Several of these run locally without an account (the MCP Python SDK, LangGraph, Pydantic AI with its test models, Temporal's test environment): install and execute them where you can.

## Chapters

For each: the sub-topics that must be covered, the case, the tool walkthrough, and the terms the chapter is first to define.

### 1. What an agent is, and when a workflow is the better choice (`01-what-is-an-agent.md`)
- Sub-topics: what an LLM is, prompt, token, context window, in one short section from zero; the model only produces text, so "acting" means your code runs what it asks for; tool calling as an idea; definition of an agent (a model in a loop that chooses its own next step); workflow versus agent (who decides the control flow: your code or the model); the common workflow patterns (prompt chaining, routing, parallelisation, orchestrator–workers, evaluator–optimiser); autonomy as a spectrum; what agents cost (latency, money, compounding error: per-step success rate to the power of the number of steps); when an agent is the right choice (unpredictable steps, verifiable result, tolerable errors) and a decision checklist.
- Case: Helpline has three jobs: answer a policy question (one call), process a standard return (workflow), handle an open-ended complaint (agent). Build all three small.
- Tool: the Anthropic Messages API: one raw tool-use round trip, so the reader sees the actual request and response shapes behind the book's `Reply`.
- Terms: LLM, prompt, token, context window, system prompt, tool, tool call, agent, agent loop, workflow, prompt chaining, routing, orchestrator–workers, evaluator–optimiser, autonomy, compounding error.

### 2. The agent loop from scratch in plain Python (`02-agent-loop.md`)
- Sub-topics: the API is stateless, so you resend the conversation each turn; message roles; a tool specification (name, description, JSON Schema); the round trip (model asks, you run, you return the result); the loop; stop conditions (final answer, step limit, token budget, wall-clock limit); parallel tool calls in one turn; every tool call must get a result; errors as results the model can read; recording a run (the trajectory) for debugging and testing; unit-testing an agent with a scripted model; what a live model changes (non-determinism).
- Build `agentkit` step by step in the text, ending at the shared file.
- Case: Helpline looks up an order and answers "where is my order", then handles a return.
- Tool: the OpenAI Responses API: the same loop with a second provider, to show the shape is the same and where the field names differ.
- Terms: message, role, stateless API, tool specification, JSON Schema, tool result, stop condition, step limit, parallel tool calls, trajectory, run, stop reason.

### 3. Designing tools (`03-designing-tools.md`)
- Sub-topics: the tool description is a prompt; naming; one tool per intent versus a thin wrapper per endpoint; input design (few parameters, enums, formats the model gets right, no IDs it must invent); output design (short, relevant, stable identifiers, pagination, truncation); errors the model can recover from (say what was wrong and what to do); idempotency and side effects marked clearly; read tools versus write tools; how many tools is too many and how to cut; validating arguments with Pydantic; strict schemas and structured outputs for tool inputs; testing tools by reading transcripts; tool search or deferred loading for large tool sets.
- Case: Helpline's first tool set mirrors the shop's REST API one-to-one and the agent keeps failing; redesign it and show the before-and-after transcripts.
- Tool: Pydantic for tool input models and validation, plus the provider option that forces tool arguments to match the schema (strict tool use).
- Terms: tool description, tool schema, idempotent, side effect, read tool, write tool, recoverable error, strict mode, tool search.

### 4. MCP: connecting agents to tools and data through a standard protocol (`04-mcp.md`)
- Sub-topics: the problem (every app re-implements every integration); what MCP is (hosts, clients, servers); the three server primitives (tools, resources, prompts) and when to use each; transports (stdio for local, streamable HTTP for remote); the lifecycle (initialise, list, call); writing a server; writing a client and wiring its tools into your own loop; authentication for remote servers (OAuth) at the level an engineer needs; security (a server's tool descriptions and results are untrusted input; tool poisoning; least privilege); when to use MCP versus a plain function; MCP versus a provider-hosted connector.
- Case: Kvartal exposes its filings search and metrics lookup as an MCP server so that its own agent and customers' agents can both use it.
- Tool: the official MCP Python SDK (`mcp`): build and run a server and a client locally.
- Terms: MCP, MCP host, MCP client, MCP server, resource, prompt (MCP primitive), transport, stdio, streamable HTTP, tool poisoning.

### 5. Planning and multi-step work (`05-planning.md`)
- Sub-topics: why long tasks fail without a plan; decomposition; plan-then-execute versus interleaved reasoning and acting (ReAct); an explicit to-do list as a tool the agent updates; re-planning when a step fails; reflection and self-checking (and its limits: a model reviewing its own work shares its blind spots); verification with something external (tests, a query, a schema); extended thinking or reasoning effort as a planning aid; knowing when the task is done (completion criteria); cost of planning steps.
- Case: Kvartal's analyst agent answers "compare gross margin trends for three companies over four quarters", which needs a dozen lookups and a calculation.
- Tool: Pydantic AI: a typed agent with tools and an output validator that sends the model back to fix its answer.
- Terms: decomposition, plan-and-execute, ReAct, to-do list (agent), re-planning, reflection, verification, completion criteria, reasoning effort.

### 6. State and memory (`06-state-and-memory.md`)
- Sub-topics: the model remembers nothing between calls; state versus memory; short-term memory (the message list) and its limits; working state outside the messages (a scratchpad or state object); long-term memory across sessions (facts, preferences, past episodes); storing memory (files, key–value, a database, vector search) and choosing by how it is read; writing memory (what to save, when, who decides); reading memory (always-loaded notes versus retrieval on demand); stale and wrong memories, correction and deletion; per-user isolation and privacy; checkpointing a conversation so it can resume.
- Case: Helpline remembers a returning customer's earlier contacts and preferences across sessions, and gets one memory wrong.
- Tool: LangGraph persistence: checkpointers for per-thread state and the store for cross-thread memory.
- Terms: state, short-term memory, long-term memory, session, thread, scratchpad, memory store, episodic memory, semantic memory, checkpoint.

### 7. Context engineering for agents (`07-context-engineering.md`)
- Sub-topics: the context window as the agent's only view of the world, and as a budget; why long runs degrade (irrelevant tool output, repeated history, lost instructions); what to keep in the window and what to keep outside it; tool-result hygiene (truncate, summarise, return references not blobs); compaction (summarising older turns) and what must survive it; clearing old tool results; files as external memory; just-in-time loading (search and read on demand instead of loading everything); sub-agents as a way to keep exploration out of the main context (brief, chapter 11 goes deep); prompt caching in a loop: how prefix caching works, why agents benefit most, keeping the prefix stable (tool list, system prompt, append-only history), what breaks the cache, and the cost arithmetic; instruction files and skills loaded on demand.
- Case: Buildr edits a large codebase; a 40-step run slows down, forgets a constraint and gets expensive. Measure token growth per step and fix it.
- Tool: the Anthropic API's context features for long-running agents: prompt caching, context editing (clearing tool results) and compaction.
- Terms: context engineering, context budget, context rot, compaction, tool-result clearing, just-in-time context, prompt caching, cache prefix, cache hit, cache write.

### 8. Code execution and sandboxes (`08-code-execution.md`)
- Sub-topics: why agents write and run code (computation, data work, building software); what can go wrong (destroying files, leaking secrets, network abuse, runaway processes); isolation levels (subprocess, container, microVM) and what each stops; resource limits (time, memory, CPU, disk); network policy (off by default, allowlists); filesystem scoping; keeping secrets out of the sandbox; getting files in and results out; stateful sessions versus one-shot runs; feeding errors back so the agent fixes its own code; a short section on computer-use agents (the same loop with a screen and a mouse) and why they need the same isolation.
- Case: Buildr runs the code it writes: tests fail, it reads the error and repairs the code, inside a sandbox with limits.
- Build a local sandbox with `subprocess`, a temporary directory and limits, and state clearly that this is not a security boundary.
- Tool: Modal Sandboxes. Name E2B and a provider-hosted code execution tool as alternatives.
- Terms: code execution, sandbox, isolation, container, microVM, resource limit, network policy, egress, computer use.

### 9. Orchestration frameworks compared (`09-frameworks.md`)
- Sub-topics: what a framework gives you (the loop, tool plumbing, state, streaming, tracing hooks, integrations) and what it costs (abstraction over the prompt, upgrade churn, debugging through layers); the same small Helpline agent (look up an order, apply policy, refund or escalate) built five ways: your own loop, LangGraph, Pydantic AI, Google ADK and Microsoft Agent Framework; for each, the core abstraction, how tools are declared, how state is held, how you test it offline, and what the code looks like; a comparison table; Mastra (TypeScript) and CrewAI in a paragraph each; how to choose, and how to keep your code portable (tools and prompts independent of the framework).
- Case: Helpline's team must pick a framework before hiring three more engineers.
- Tool: this chapter is the tool walkthrough. Run each framework locally with a fake or test model where it supports one; where a framework cannot run without a provider account, say so and write from the documentation.
- This chapter may be up to 6,000 words.
- Terms: orchestration framework, graph (agent framework), node, edge, state graph, dependency injection (agent framework), runner, portability.

### 10. Durable, long-running agents (`10-durable-agents.md`)
- Sub-topics: what breaks when a run lasts minutes or days (process restarts, deploys, timeouts, rate limits); what must survive a crash; checkpoints and resumption by hand; retries, backoff and which failures to retry; idempotency keys so a retried refund is not paid twice; at-least-once execution and why tools must tolerate it; durable execution as an idea (record every step's result, replay to recover); workflows and activities, determinism rules, timers and waiting for days, signals; where the model call and each tool call sit in that model; when durable execution is overkill.
- Case: Helpline's refund agent crashes after the payment call and before recording it; on restart it pays twice. Fix it by hand, then with durable execution.
- Tool: Temporal (Python SDK); run it in the test environment if it works locally.
- Terms: durable execution, checkpoint (durable), resumption, retry policy, exponential backoff, idempotency key, at-least-once execution, workflow (Temporal), activity, replay, signal.

### 11. Multi-agent design (`11-multi-agent.md`)
- Sub-topics: what a sub-agent is (another loop with its own context, tools and instructions); the real reasons to split (context isolation, parallelism, different tools or permissions, different models) and the bad ones (it sounds organised); patterns: orchestrator with sub-agents, handoffs, agents as tools, pipelines, a reviewer; what crosses the boundary (the brief going in, the summary coming out) and what is lost; writing a good brief; parallel sub-agents and merging their results; cost (several times the tokens) and failure modes (duplicated work, conflicting edits, lost context, runaway spawning); when one agent with good context engineering is better; a paragraph on agent-to-agent protocols (A2A).
- Case: Kvartal's research agent fans out one sub-agent per company to read filings, then writes one report.
- Tool: the OpenAI Agents SDK* (handoffs and agents as tools); CrewAI discussed in a paragraph.
- Terms: sub-agent, orchestrator, handoff, agent as a tool, brief, context isolation, fan-out, A2A.

### 12. Human in the loop (`12-human-in-the-loop.md`)
- Sub-topics: which actions need a person (irreversible, expensive, outward-facing, outside policy); approval gates enforced in code, not in the prompt; pausing a run and resuming it later (minutes or days) with its state; what the approver must see to decide well (the action, the evidence, the alternative); approve, edit, reject, and feeding the decision back to the model; escalation and handing the whole conversation to a person; timeouts when nobody answers; approval fatigue and how to tune what gets asked; interrupting a running agent; audit trail.
- Case: Helpline issues refunds: under $200 automatically, over $200 only after a human approves. Show a model that tries to skip the gate and a gate it cannot skip.
- Tool: LangGraph's `interrupt` and resume, run locally.
- Terms: human in the loop, approval gate, interrupt, resume, escalation, approval fatigue, audit trail.

### 13. Background agents and internal agents for business teams (`13-background-agents.md`)
- Sub-topics: agents with no chat window: triggered by a webhook, a queue message, a schedule or a file landing; the shape (trigger, queue, worker, result posted somewhere); no user to ask, so the agent needs clear completion criteria, a budget and a way to report failure; deduplicating events and concurrency limits; where the output goes (a ticket, a pull request, a chat message, a draft for review); internal agents built for sales, support, finance or operations teams: finding the task worth automating, access to internal systems, starting as a draft-for-review tool, measuring adoption and time saved, not only accuracy; the forward-deployed way of working (sit with the users, ship small, iterate weekly).
- Case: Kvartal's finance operations team gets an agent that, when a new earnings filing arrives, extracts the key figures and drafts the internal summary for an analyst to approve.
- Tool: a FastAPI webhook receiver with a job queue and a Slack message for the result (Slack Bolt for Python*, or Slack's incoming webhooks).
- Terms: background agent, trigger, webhook, event-driven, job queue, worker, deduplication, internal agent, adoption.

### 14. Latency, quality and cost trade-offs (`14-latency-quality-cost.md`)
- Sub-topics: the three-way trade-off, and that you measure it rather than guess; where an agent's time goes (model calls, tool calls, sequential steps); where the money goes (input tokens re-sent every step dominate); measuring per-step latency, tokens and cost from the run record; levers: fewer steps, parallel tool calls, smaller or faster models for sub-tasks, routing by difficulty, prompt caching, trimming context, output length, streaming and time to first token for perceived speed, batch processing for work nobody is waiting on; reasoning effort as a dial; budgets and hard limits per task; reading a trace; setting a target (for example p95 latency and cost per resolved task) and checking it with an eval; a short self-contained note on evaluating agents (task completion, trajectory, cost) pointing to Book 5.
- Case: Helpline's agent takes 38 seconds and costs too much per resolved ticket; cut both without lowering the resolution rate. All figures are the book's illustrations.
- Tool: Langfuse tracing: see one agent run as a tree of timed, costed spans.
- Terms: latency, time to first token, p95, cost per task, model routing, reasoning effort dial, trace, span, budget.

### 15. Permissions and safety for agents that take actions (`15-permissions-and-safety.md`)
- Sub-topics: the risk is the combination of untrusted input, access to private data and the ability to act; prompt injection explained from zero (direct and indirect), and why a prompt cannot fully prevent it; least privilege (give the agent only the tools and data the task needs); acting with the user's identity and permissions, never a shared super-user; enforcing limits in the tool layer (amount caps, allowlists, rate limits, tenant checks); separating read and write; confirmation for dangerous actions; treating tool results and retrieved text as data; limiting egress so data cannot be sent out; dry-run modes; audit logs; kill switches and per-task budgets; testing with adversarial cases. Say that Book 8 covers security and compliance in depth.
- Case: Helpline reads a customer email that contains hidden instructions to refund another customer's order. Show the attack succeeding against a naive agent and failing against layered controls.
- Tool: the Claude Agent SDK's permission model (allowed and disallowed tools, permission modes, hooks) as one worked example of permissions built into an agent runtime.
- Terms: prompt injection, indirect prompt injection, least privilege, allowlist, tenant isolation, confused deputy, dry run, kill switch, audit log.

### 16. Capstone: a production agent (`16-capstone.md`)
- Build one Helpline agent that brings the book together: well-designed tools, a plan for multi-step cases, memory of the customer, context kept small, an approval gate for refunds over $200, checkpointed and safe to resume, permission checks in the tool layer, a run record with latency and cost, and a small test suite of scripted scenarios including an injection attempt and a crash mid-refund.
- Self-contained: other chapters are being written at the same time, so build on `agentkit` and `worlds/helpline.py` only, and re-implement the pieces you need in `code/ch16/`.
- Tool: a mapping, mostly in prose and one table, from each module of the capstone to the industry tools that could replace it (a framework for the loop, Temporal for durability, MCP for tools, Langfuse for tracing, a sandbox provider) and how to decide which to adopt first. No new API code is required.
- May be up to 6,500 words.
- Terms: no new technical terms required; define any you add.

### 17. The agent system design interview (`17-system-design-interview.md`)
- A framework for answering an agent design question (clarify the task and its users; decide workflow or agent; tools; context and memory; control and safety; failure and durability; evaluation; latency and cost; rollout), then three fully worked answers: a customer-support agent that takes actions, a research agent over a document corpus, and a coding agent that opens pull requests. For each: the clarifying questions, the design, the trade-offs said out loud, the numbers estimated, and the follow-up questions with answers. End with common weak answers and how to improve them.
- No code, no tool walkthrough, no Terms section, no Interview questions section (the whole chapter is one). Keep What you will learn and Summary. Include a set of practice questions for the reader instead of Exercises.
- Do not claim that companies run this interview in a particular way; say it is a preparation framework.
