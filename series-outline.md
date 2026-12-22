# AI Engineering series: outline

Eight books for a working software engineer who is new to AI. Each book starts from zero on its topic, defines every term at first use, and ends at production depth. Topics, tools and emphasis come from the job-posting research in `/Users/aishwaryabhargava/ai/reports/Sweden AI startups and skills.md`.

## Decisions from the interview

- **Reader:** working engineer, new to AI. No programming basics; everything about LLMs from zero.
- **Books:** 8, full-length, 12–16 chapters each (roughly 60,000–80,000 words).
- **Code:** Python only, runnable, with a `code/` folder per book.
- **Every chapter has:** plain-language explanation with terms defined, a worked case scenario, runnable code built step by step, one industry tool walkthrough (presented as a swappable option), and interview questions plus exercises with solutions.
- **Format:** Markdown, one folder per book under `/Users/aishwaryabhargava/ai/books/`, one file per chapter.
- **Writing order:** Evals, Agents, LLM applications, RAG, LLMOps, Foundations, Fine-tuning and inference, Coding agents and safety.
- **Reading order:** the book numbers below (1 to 8).

Tools are taught as examples of a practice, because the postings describe practices and rarely name products. Tools marked * are not named in the Swedish postings and are included as editorial choices.

## Running case studies

Fictional companies modelled on the kinds of products Swedish AI startups build. They recur across books so the reader sees one system from several angles.

- **Lexa:** a legal assistant that answers questions over contracts and case files, with citations.
- **Journa:** a clinical note-taker that turns doctor–patient conversations into structured records.
- **Buildr:** an agent that builds and edits web apps from chat instructions.
- **Kvartal:** search and Q&A over company earnings calls and financial filings.
- **Helpline:** a customer-support agent that looks up orders and takes actions through tools.

---

## Book 1 — Foundations for AI Engineers

What a software engineer must add before the LLM books: production Python for AI work, data, cloud, and enough machine learning to reason about models.

Tools: Python, FastAPI*, Postgres, Docker, Kubernetes, Terraform, GitHub Actions, one cloud (GCP), SQL, BigQuery, Airflow, pandas, scikit-learn, PyTorch.

1. What an AI Engineer does in 2026, and how the role differs from ML Engineer and software engineer
2. Production Python for AI work: typing, async, packaging, testing — case: Helpline's first service
3. APIs and services: building and calling HTTP APIs, streaming responses, retries and idempotency
4. Postgres for AI applications: schemas, indexes, JSON, transactions — case: Lexa's document store
5. System design basics: queues, caches, background jobs, rate limits
6. Distributed systems you will actually meet: timeouts, partial failure, at-least-once delivery
7. Containers and Kubernetes: from a Dockerfile to a running deployment
8. Cloud and infrastructure as code: one cloud in depth, Terraform, secrets
9. CI/CD: tests, builds and safe releases with GitHub Actions
10. SQL beyond basics and analytical thinking — case: Kvartal's usage analytics
11. Data pipelines: batch and streaming, orchestration with Airflow, data quality
12. Statistics and experiments: distributions, confidence intervals, A/B tests
13. Machine learning from zero: training, validation, overfitting, metrics, with scikit-learn
14. Deep learning and transformers in plain language: tokens, embeddings, attention, what a model's weights are
15. Capstone: deploy a small service with a database, a pipeline and a trained classifier

## Book 2 — LLM Applications and Context Engineering

How to build reliable features on top of model APIs.

Tools: OpenAI, Anthropic and Gemini SDKs; Pydantic; LangChain and LlamaIndex shown as optional layers; Hugging Face.

1. How LLMs work, for builders: tokens, context windows, sampling, why outputs vary
2. Your first calls: messages, system prompts, parameters, streaming — case: Helpline answers one question
3. Prompt design: instructions, examples, roles, and how to iterate on a prompt
4. Structured outputs and extraction: schemas, validation, repair — case: Journa turns a transcript into a record
5. Tool calling basics: letting the model call your functions
6. Context engineering: what goes in the window, in what order, and what to leave out — case: Lexa's long contracts
7. Managing long conversations: summarising, trimming, memory notes
8. Prompt caching, batching and token budgets: cost and latency from day one
9. Choosing a model per task: capability, price, speed, and when to route between models
10. Grounding and hallucination control: citations, refusals, "I don't know"
11. Multimodal inputs: documents, images and audio — case: Journa's audio pipeline
12. When not to use an LLM: rules, classifiers and search as alternatives
13. Frameworks or your own code: LangChain, LlamaIndex and the case for thin wrappers
14. Failure modes and defensive design: timeouts, bad outputs, provider outages
15. Capstone: ship an extraction and Q&A feature end to end

## Book 3 — Retrieval and RAG

Giving models the right information: search, embeddings, documents and knowledge graphs.

Tools: Postgres with pgvector*, Elasticsearch/OpenSearch, Neo4j, Typesense, rerankers, Hugging Face embedding models.

1. Why retrieval: what models don't know and what RAG does about it
2. Information retrieval from zero: keyword search, BM25, ranking — case: Kvartal's first search box
3. Embeddings: what they are, how to choose and test an embedding model
4. Vector search: indexes, approximate search, filters, pgvector and dedicated stores
5. Document parsing: PDFs, tables, scans, and why this step decides quality — case: Lexa's contract ingestion
6. Chunking and indexing strategies
7. Your first RAG pipeline end to end
8. Hybrid search and reranking: combining keyword and vector, bi- and cross-encoders
9. Query understanding: rewriting, expansion, multi-step questions
10. Citations and provenance: showing where every answer came from — case: Lexa's cited answers
11. Agentic search: letting the model decide what to look up
12. Knowledge graphs, entity resolution and GraphRAG with Neo4j — case: Kvartal links companies, people and filings
13. RAG over structured data: text-to-SQL and its risks
14. Multi-tenant search at scale: permissions, freshness, cost
15. Capstone: a cited Q&A system over a large document set

## Book 4 — Agents

Systems where the model plans, uses tools and works over many steps.

Tools: provider tool-calling APIs, MCP, LangGraph, Pydantic AI, Google ADK*, Microsoft Agent Framework*, Temporal, Modal sandboxes; Mastra and CrewAI discussed.

1. What an agent is, and when a workflow is the better choice
2. The agent loop from scratch in plain Python — case: Helpline looks up an order
3. Designing tools: names, descriptions, inputs, errors the model can recover from
4. MCP: connecting agents to tools and data through a standard protocol
5. Planning and multi-step work: decomposition, to-do lists, reflection
6. State and memory: short-term, long-term, and what to persist
7. Context engineering for agents: keeping long runs on track — case: Buildr edits a large codebase
8. Code execution and sandboxes — case: Buildr runs what it writes
9. Orchestration frameworks compared: the same small agent built in LangGraph, Pydantic AI, Google ADK* and Microsoft Agent Framework*, versus your own loop
10. Durable, long-running agents: retries, checkpoints and resumption with Temporal
11. Multi-agent design: orchestrators, sub-agents, handoffs, and when it is worth it
12. Human in the loop: approvals, interrupts, escalation — case: Helpline issues a refund
13. Background agents triggered by events, and internal agents for business teams
14. Latency, quality and cost trade-offs in agent design
15. Permissions and safety for agents that take actions
16. Capstone: a production agent with tools, memory, approvals and durability
17. The agent system design interview: walking through a design question end to end

## Book 5 — Evals

Measuring whether an AI system works, for every kind of system the earlier books build.

Tools: Braintrust, Langfuse, LangSmith, MLflow GenAI; pytest; Ragas*, promptfoo* and DeepEval* as optional alternatives.

1. Why evals: the difference between a demo and a product
2. Vocabulary from zero: test cases, datasets, scorers, metrics, baselines
3. Your first eval in plain Python — case: Helpline's answer quality
4. Building eval datasets: real traffic, edge cases, synthetic data, reference answers
5. Code-based scorers: exact match, schemas, assertions — case: Journa's structured records
6. LLM-as-judge: writing, calibrating and trusting a judge
7. Human and domain-expert review: rubrics, agreement, review queues — case: lawyers grade Lexa
8. Error analysis: reading traces, grouping failures, deciding what to fix
9. Evaluating retrieval and RAG: search quality, grounding, citations — case: Kvartal
10. Evaluating agents: task completion, trajectories, tool use, cost — case: Buildr
11. Evaluating extraction, classification, summarisation and conversation
12. Regression suites and CI: evals on every change
13. Online evaluation: A/B tests, noisy outcomes, production feedback
14. Evals for fine-tuned and self-hosted models versus frontier models
15. Statistics for evals: sample size, variance, when a difference is real
16. Capstone: an eval programme for one product, from first dataset to release gate
17. The evals system design interview: walking through a design question end to end

## Book 6 — LLMOps and Production Reliability

Running AI systems in production: seeing what they do, what they cost, and keeping them up.

Tools: OpenTelemetry, Langfuse, LangSmith, MLflow and its Prompt Registry, Datadog/Grafana/Sentry, a model gateway (LiteLLM*).

1. What changes when an LLM feature goes to production
2. Tracing from zero: prompts, tool calls and retrievals as spans — case: one slow Helpline request
3. Logging and privacy: what to store, what to redact
4. Monitoring quality in production: sampling, online scorers, drift
5. Cost control: token accounting, budgets, caching — case: Kvartal's bill triples
6. Latency: streaming, parallelism, smaller models, time to first token
7. Guardrails: input and output checks, and their limits
8. Model gateways and multi-provider routing: fallbacks and outages
9. Versioning prompts, models and application code together
10. Rollouts: shadow traffic, canaries, A/B tests, rollback
11. Model upgrades and deprecations: migrating without regressions
12. API versus self-hosted: a cost and risk framework
13. Incidents and on-call for AI systems — case: Journa starts producing wrong records
14. Capstone: an operations setup for a live agent

## Book 7 — Fine-tuning and Inference

Changing models and serving them yourself. Narrower demand, concentrated at a few employers.

Tools: PyTorch, Hugging Face (Transformers, PEFT*), vLLM, Modal, ONNX/TensorRT, Vertex AI/SageMaker.

1. Prompt, RAG or fine-tune: how to decide
2. Transformer internals, enough to train one: layers, loss, gradients
3. PyTorch from zero for this purpose
4. Datasets for fine-tuning: collection, cleaning, synthetic data — case: Journa's medical vocabulary
5. Supervised fine-tuning end to end
6. Parameter-efficient methods: LoRA and adapters
7. Fine-tuning through provider APIs versus open models
8. Post-training: preference optimisation and reinforcement fine-tuning — case: Buildr's coding model
9. Distillation: a small model that copies a large one
10. Evaluating a trained model and tracing regressions back to data
11. Serving open models: vLLM, batching, throughput and latency
12. GPUs, capacity and cost: sizing, autoscaling, multi-tenancy
13. Quantisation, compression and edge inference
14. Capstone: fine-tune, evaluate and serve a model that beats a prompt-only baseline

## Book 8 — Coding Agents, Safety and Compliance

Working with AI coding tools with judgment, and building AI systems that are secure and lawful.

Tools: Claude Code, Cursor, Codex, Copilot; SOC 2, ISO 27001, GDPR, EU AI Act*, EU MDR.

1. How coding agents work, using what Book 4 taught
2. Directing a coding agent: specifying tasks, context, constraints
3. Repo rules, skill files and playbooks
4. Reviewing code you did not write
5. Verification on every change: tests, evals, and keeping a codebase coherent — case: Buildr's own team
6. The threat model for AI systems: what can go wrong and who is attacking
7. Prompt injection: how it works and layered defences — case: Helpline reads a hostile email
8. Permissions, tenant isolation and least privilege for agents — case: Lexa's client separation
9. Controls that scale with autonomy: approvals, limits, audit logs
10. Data protection: GDPR basics, data residency, retention, provider agreements
11. The EU AI Act for engineers: risk classes and what they require
12. Regulated deployment: medical device rules, SOC 2, ISO 27001 — case: Journa in a hospital
13. Red-teaming and safety evals
14. Capstone: a security and compliance review of a production agent

---

## Notes

- **TypeScript:** a third of the Swedish postings ask for it and the series is Python only, so this remains a gap to close separately.
- **Thin-evidence content:** computer-use agents, LoRA, vLLM and the EU AI Act have little or no support in the postings and are included as editorial choices.
- **Voice and multimodal**, **forward-deployed work** and **knowledge graphs** are covered as chapters (Book 2 ch. 11, Book 4 ch. 13, Book 3 ch. 12), not as separate books.
