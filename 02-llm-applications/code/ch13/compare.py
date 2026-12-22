"""What each version actually sent: capture every prompt and print the facts.

Run from code/:  python -m ch13.compare
"""
from __future__ import annotations

from typing import Any

import llama_index.core.instrumentation as instrument
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from llama_index.core import MockEmbedding, Settings
from llama_index.core.instrumentation.event_handlers.base import BaseEventHandler
from llama_index.core.instrumentation.events.llm import LLMCompletionStartEvent

from ch13 import langchain_version, llamaindex_version, plain_version, prompts
from ch13.schema import schema_text
from ch13.scripted import QUESTION, REPLIES, TRANSCRIPT
from ch13.thin import Client
from common.llm import ScriptedModel


def sent_by_plain() -> list[str]:
    model = ScriptedModel.replay(REPLIES)
    client = Client(model, log=None)
    plain_version.extract(client, TRANSCRIPT)
    plain_version.answer(client, TRANSCRIPT, QUESTION)
    return [c["system"] + "\n" + "\n".join(str(m["content"]) for m in c["messages"]) for c in model.calls]


class _Capture(BaseCallbackHandler):
    def __init__(self) -> None:
        self.prompts: list[str] = []

    def on_chat_model_start(self, serialized: dict, messages: list[list[Any]], **kwargs: Any) -> None:
        self.prompts += ["\n".join(str(m.content) for m in request) for request in messages]


def sent_by_langchain() -> list[str]:
    capture = _Capture()
    extract_chain, answer_chain = langchain_version.build(FakeListChatModel(responses=REPLIES))
    config = {"callbacks": [capture]}
    extract_chain.invoke({"transcript": TRANSCRIPT, "schema": schema_text()}, config=config)
    answer_chain.invoke({"transcript": TRANSCRIPT, "question": QUESTION}, config=config)
    return capture.prompts


class _Events(BaseEventHandler):
    prompts: list[str] = []

    @classmethod
    def class_name(cls) -> str:
        return "_Events"

    def handle(self, event: Any, **kwargs: Any) -> None:
        if isinstance(event, LLMCompletionStartEvent):
            self.prompts.append(event.prompt)


def sent_by_llamaindex() -> list[str]:
    Settings.embed_model = MockEmbedding(embed_dim=8)
    events = _Events()
    instrument.get_dispatcher().add_event_handler(events)
    llm = llamaindex_version.ScriptedLLM(responses=REPLIES)
    llamaindex_version.extract(llm, TRANSCRIPT)
    llamaindex_version.answer(llm, TRANSCRIPT, QUESTION)
    return events.prompts


def describe(name: str, sent: list[str]) -> None:
    print(f"{name}: {len(sent)} calls")
    for i, prompt in enumerate(sent, 1):
        ours = prompts.EXTRACT_SYSTEM in prompt or prompts.ANSWER_SYSTEM in prompt
        facts = [
            f"{len(prompt):>5} chars",
            f"our system prompt: {'yes' if ours else 'NO '}",
            f"transcript: {'yes' if 'Thank you, doctor.' in prompt else 'NO '}",
            f"schema copies: {prompt.count('Drug name as said in the consultation')}",
            f"rejected reply: {'yes' if 'null' in prompt else 'no'}",
        ]
        print(f"  call {i}  " + "   ".join(facts))


def main() -> None:
    describe("plain", sent_by_plain())
    describe("langchain", sent_by_langchain())
    describe("llamaindex", sent_by_llamaindex())


if __name__ == "__main__":
    main()
