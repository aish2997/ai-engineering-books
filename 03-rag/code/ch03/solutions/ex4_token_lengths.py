"""Exercise 4: how many chunks would a model's input limit cut short?

Run from the code/ folder:  python -m ch03.solutions.ex4_token_lengths
"""

from __future__ import annotations

from ragkit import chunk_corpus, load_corpus, searchable

from ch03.real_model import MINILM, STEmbedder

if __name__ == "__main__":
    embedder = STEmbedder(MINILM)
    limit = embedder.model.max_seq_length
    tokenizer = embedder.model.tokenizer
    docs = load_corpus()
    print(f"{MINILM}: input limit {limit} tokens")
    chunks = chunk_corpus(docs)
    counts = [len(tokenizer.tokenize(searchable(c))) + 2 for c in chunks]  # +2: start and end markers
    print(f"  {len(chunks)} chunks: {min(counts)} to {max(counts)} tokens, {sum(n > limit for n in counts)} over the limit")
    whole = [len(tokenizer.tokenize(d.text)) + 2 for d in docs]
    print(f"  whole reports: {min(whole)} to {max(whole)} tokens, so {sum(n > limit for n in whole)} of {len(docs)} would lose their end")
