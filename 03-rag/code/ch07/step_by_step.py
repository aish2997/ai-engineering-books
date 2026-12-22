"""One question through every stage, printing what each stage produces.

Run from code/:  python -m ch07.step_by_step
"""

from common import get_model
from ragkit import SYSTEM, BM25Index, answer, build_prompt, chunk_corpus, load_corpus, reader_model

QUESTION = "What was Brenna's gross margin in the third quarter of 2025?"

# Ingest: load, chunk, index. Done once, before any question arrives.
docs = load_corpus()
chunks = chunk_corpus(docs)
index = BM25Index(chunks)
print(f"1. loaded {len(docs)} reports")
print(f"2. cut them into {len(chunks)} chunks")
print(f"3. indexed {len(index.doc_freq)} distinct terms\n")

# Query: retrieve, build the prompt, generate, cite.
hits = index.search(QUESTION, k=3)
print(f"4. retrieved for: {QUESTION}")
for rank, hit in enumerate(hits, start=1):
    print(f"   {rank}. {hit.score:5.2f}  {hit.chunk.id}")

prompt = build_prompt(QUESTION, [h.chunk for h in hits])
print("\n5. the prompt\n--- system ---")
print(SYSTEM)
print("--- user ---")
print(prompt)

result = answer(get_model(reader_model()), QUESTION, hits)
print("\n6. the answer")
print("  ", result.text)
print("7. cited:", result.cited)
print("   sources passed:", [c.id for c in result.chunks])
print(f"   tokens: {result.reply.input_tokens} in, {result.reply.output_tokens} out")
