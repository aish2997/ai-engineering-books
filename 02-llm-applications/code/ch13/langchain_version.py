"""The feature with LangChain, run offline on LangChain's own fake chat model.

Run from code/:  python -m ch13.langchain_version
Needs the packages in ch13/requirements.txt.
"""
from __future__ import annotations

from typing import Any

from langchain_classic.output_parsers import OutputFixingParser
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.messages import BaseMessage
from langchain_core.output_parsers import PydanticOutputParser, StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

from ch13 import prompts
from ch13.plain_version import print_result
from ch13.schema import Record, schema_text
from ch13.scripted import QUESTION, REPLIES, TRANSCRIPT


class PromptLogger(BaseCallbackHandler):
    """Prints every request LangChain makes to a chat model."""

    def __init__(self, width: int = 100) -> None:
        self.calls = 0
        self.width = width

    def on_chat_model_start(self, serialized: dict[str, Any], messages: list[list[BaseMessage]], **kwargs: Any) -> None:
        for request in messages:
            self.calls += 1
            print(f"[call {self.calls}] {len(request)} message(s)")
            for message in request:
                text = str(message.content).replace("\n", " ")
                print(f"    {message.type}: {text[:self.width]!r}... ({len(text)} chars)")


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


def main() -> None:
    model = FakeListChatModel(responses=REPLIES)
    extract_chain, answer_chain = build(model)
    logger = PromptLogger()
    config = {"callbacks": [logger]}

    record = extract_chain.invoke({"transcript": TRANSCRIPT, "schema": schema_text()}, config=config)
    reply = answer_chain.invoke({"transcript": TRANSCRIPT, "question": QUESTION}, config=config)
    print_result(record, reply)
    print(f"\n{logger.calls} model calls")


if __name__ == "__main__":
    main()
