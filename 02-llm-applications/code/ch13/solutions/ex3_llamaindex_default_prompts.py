"""Exercise 3: list the prompts a LlamaIndex query engine will use, before any call.

Run from code/:  python -m ch13.solutions.ex3_llamaindex_default_prompts
"""
from __future__ import annotations

from llama_index.core import Document, MockEmbedding, Settings, SummaryIndex

from ch13.llamaindex_version import ScriptedLLM
from ch13.scripted import TRANSCRIPT

if __name__ == "__main__":
    Settings.embed_model = MockEmbedding(embed_dim=8)
    index = SummaryIndex.from_documents([Document(text=TRANSCRIPT)])
    engine = index.as_query_engine(llm=ScriptedLLM(responses=[]), response_mode="refine")
    for name, prompt in engine.get_prompts().items():
        lines = [line for line in prompt.get_template().splitlines() if line.strip()]
        print(f"== {name}: {type(prompt).__name__}, {len(lines)} lines; the first three:")
        print("\n".join("   " + line for line in lines[:3]) + "\n")
