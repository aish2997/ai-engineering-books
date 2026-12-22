"""Exercise 4: adopt one piece. LlamaIndex's sentence splitter, nothing else.

No index, no query engine, no LLM class: the splitter turns text into chunks
and plain code decides what to do with them.

Run from code/:  python -m ch13.solutions.ex4_one_piece
"""
from __future__ import annotations

from llama_index.core.node_parser import SentenceSplitter

from ch13.scripted import TRANSCRIPT
from common.llm import estimate_tokens

if __name__ == "__main__":
    long_transcript = "\n".join([TRANSCRIPT] * 6)  # stands in for an hour-long consultation
    chunks = SentenceSplitter(chunk_size=1024, chunk_overlap=0).split_text(long_transcript)
    print(f"{estimate_tokens(long_transcript)} tokens (estimated) -> {len(chunks)} chunks")
    for i, chunk in enumerate(chunks, 1):
        first, last = chunk.splitlines()[0], chunk.splitlines()[-1]
        print(f"  chunk {i}: ~{estimate_tokens(chunk):>4} tokens  {first[:38]!r} ... {last[-38:]!r}")
