"""Tool walkthrough: the chapter's pipeline in LlamaIndex, run offline.

Run from code/ (needs `pip install -r ch07/requirements.txt`):
    python -m ch07.llamaindex_demo

No account and no download: the embedding model is the book's ToyEmbedder
behind LlamaIndex's embedding interface, and the language model is either
LlamaIndex's MockLLM or the book's offline reader behind its LLM interface.
"""

from __future__ import annotations

from typing import Any

from llama_index.core import PromptTemplate, SimpleDirectoryReader, VectorStoreIndex
from llama_index.core.embeddings import BaseEmbedding
from llama_index.core.llms import CompletionResponse, CompletionResponseGen, CustomLLM, LLMMetadata, MockLLM
from llama_index.core.llms.callbacks import llm_completion_callback
from llama_index.core.node_parser import MarkdownNodeParser
from llama_index.core.postprocessor.types import BaseNodePostprocessor
from llama_index.core.schema import MetadataMode, NodeWithScore, QueryBundle, TextNode

from common import ToyEmbedder, get_model
from ragkit import CORPUS, SYSTEM, chunk_corpus, load_corpus, load_questions, reader_model, searchable

from .pipeline import build, is_correct

QUESTION = "What was Brenna's gross margin in the third quarter of 2025?"


class ToyEmbedding(BaseEmbedding):
    """The book's ToyEmbedder behind LlamaIndex's embedding interface."""

    _toy: ToyEmbedder = ToyEmbedder()

    def _get_query_embedding(self, query: str) -> list[float]:
        return self._toy.embed_one(query)

    def _get_text_embedding(self, text: str) -> list[float]:
        return self._toy.embed_one(text)

    async def _aget_query_embedding(self, query: str) -> list[float]:
        return self._toy.embed_one(query)


class BookLLM(CustomLLM):
    """The book's model interface behind LlamaIndex's LLM interface. Keeps every prompt it is sent."""

    system: str = SYSTEM
    prompts: list[str] = []
    _model: Any = get_model(reader_model())

    @property
    def metadata(self) -> LLMMetadata:
        return LLMMetadata(context_window=200_000, num_output=1024, model_name="book-reader")

    @llm_completion_callback()
    def complete(self, prompt: str, **kwargs: Any) -> CompletionResponse:
        self.prompts.append(prompt)
        return CompletionResponse(text=self._model.complete(prompt, system=self.system).text)

    @llm_completion_callback()
    def stream_complete(self, prompt: str, **kwargs: Any) -> CompletionResponseGen:
        yield self.complete(prompt, **kwargs)


class SourceTags(BaseNodePostprocessor):
    """Wrap each retrieved node the way ragkit.build_prompt does."""

    def _postprocess_nodes(self, nodes: list[NodeWithScore], query_bundle: QueryBundle | None = None) -> list[NodeWithScore]:
        out = []
        for n in nodes:
            text = f'<source id="{n.node.node_id}" title="{n.node.metadata["title"]}">\n{n.node.text}\n</source>'
            out.append(NodeWithScore(node=TextNode(id_=n.node.node_id, text=text), score=n.score))
        return out


def part_a_defaults() -> None:
    """Ingest, index and query in a few lines, with everything left at its default."""
    documents = SimpleDirectoryReader(str(CORPUS), required_exts=[".md"]).load_data()
    nodes = MarkdownNodeParser().get_nodes_from_documents(documents)
    index = VectorStoreIndex(nodes, embed_model=ToyEmbedding())
    # MockLLM returns the prompt it was sent as its "answer": the quickest way to read that prompt.
    engine = index.as_query_engine(llm=MockLLM(), similarity_top_k=2)
    response = engine.query(QUESTION)
    print(f"A. defaults: {len(documents)} documents, {len(nodes)} nodes")
    print("prompt templates in this engine:", list(engine.get_prompts().keys()))
    print("--- the prompt LlamaIndex sent (echoed by MockLLM) ---")
    print(str(response))
    print("--- end of prompt ---")


def part_b_same_pipeline() -> None:
    """The same chunks, embedding text and prompt as ragkit, run through LlamaIndex."""
    chunks = chunk_corpus(load_corpus())
    nodes = [
        TextNode(
            id_=c.id, text=c.text, metadata={"title": c.title, "section": c.section},
            # Render "Title. Section. text", which is exactly ragkit's searchable(chunk).
            metadata_template="{value}", metadata_seperator=". ", text_template="{metadata_str}. {content}",
        )
        for c in chunks
    ]
    assert nodes[0].get_content(metadata_mode=MetadataMode.EMBED) == searchable(chunks[0])
    index = VectorStoreIndex(nodes, embed_model=ToyEmbedding())
    llm = BookLLM()
    engine = index.as_query_engine(
        llm=llm, similarity_top_k=5, node_postprocessors=[SourceTags()],
        text_qa_template=PromptTemplate("{context_str}\n\nQuestion: {query_str}"),
    )
    response = engine.query(QUESTION)
    print("\nB. our chunks and our prompt")
    print("answer:", str(response))
    print("sources:", [(n.node.node_id, round(n.score, 3)) for n in response.source_nodes[:3]], "...")
    print("first 150 characters of the prompt:", repr(llm.prompts[-1][:150]))

    ours = build("vector", k=5)
    same = right = 0
    questions = load_questions()
    for q in questions:
        theirs = str(engine.query(q["question"]))
        same += theirs == ours.ask(q["question"]).text
        right += is_correct(q, theirs)
    print(f"all {len(questions)} questions: {right} right; {same} answers identical to the ragkit pipeline's")


if __name__ == "__main__":
    part_a_defaults()
    part_b_same_pipeline()
