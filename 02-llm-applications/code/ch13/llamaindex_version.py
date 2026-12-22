"""The feature with LlamaIndex, run offline on a scripted CustomLLM.

Run from code/:  python -m ch13.llamaindex_version
Needs the packages in ch13/requirements.txt.
"""
from __future__ import annotations

from typing import Any

import llama_index.core.instrumentation as instrument
from llama_index.core import ChatPromptTemplate, Document, MockEmbedding, PromptTemplate, Settings, SummaryIndex
from llama_index.core.instrumentation.event_handlers.base import BaseEventHandler
from llama_index.core.instrumentation.events.base import BaseEvent
from llama_index.core.instrumentation.events.llm import LLMCompletionStartEvent
from llama_index.core.llms import ChatMessage, CompletionResponse, CompletionResponseGen, CustomLLM, LLMMetadata
from llama_index.core.llms.callbacks import llm_completion_callback
from llama_index.core.program import LLMTextCompletionProgram
from pydantic import ValidationError

from ch13 import prompts
from ch13.plain_version import print_result
from ch13.schema import Record, describe_errors, schema_text
from ch13.scripted import QUESTION, REPLIES, TRANSCRIPT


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

    @llm_completion_callback()
    def stream_complete(self, prompt: str, formatted: bool = False, **kwargs: Any) -> CompletionResponseGen:
        yield self.complete(prompt, formatted=formatted, **kwargs)


class PromptLogger(BaseEventHandler):
    """Prints the start and the end of every prompt LlamaIndex sends to an LLM."""

    calls: int = 0
    head: int = 90
    tail: int = 150

    @classmethod
    def class_name(cls) -> str:
        return "PromptLogger"

    def handle(self, event: BaseEvent, **kwargs: Any) -> None:
        if isinstance(event, LLMCompletionStartEvent):
            self.calls += 1
            text = event.prompt.replace("\n", " ")
            print(f"[call {self.calls}] {len(text)} chars")
            print(f"    starts: {text[:self.head]!r}")
            print(f"    ends:   {text[-self.tail:]!r}")


def chat_template(system: str, user: str) -> ChatPromptTemplate:
    return ChatPromptTemplate(
        message_templates=[ChatMessage(role="system", content=system), ChatMessage(role="user", content=user)]
    )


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


def main() -> None:
    Settings.embed_model = MockEmbedding(embed_dim=8)  # never used; stops LlamaIndex looking for a real one
    logger = PromptLogger()
    instrument.get_dispatcher().add_event_handler(logger)

    llm = ScriptedLLM(responses=REPLIES)
    record = extract(llm, TRANSCRIPT)
    reply = answer(llm, TRANSCRIPT, QUESTION)
    print_result(record, reply)
    print(f"\n{logger.calls} model calls")


if __name__ == "__main__":
    main()
