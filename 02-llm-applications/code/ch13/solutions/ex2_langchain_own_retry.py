"""Exercise 2: keep LangChain's prompt, model and parser; write the retry yourself.

The second call now carries the system prompt, the transcript and the shared
repair prompt, exactly like the plain version.

Run from code/:  python -m ch13.solutions.ex2_langchain_own_retry
"""
from __future__ import annotations

from langchain_core.exceptions import OutputParserException
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import ChatPromptTemplate

from ch13 import prompts
from ch13.compare import _Capture, describe
from ch13.schema import Record, schema_text
from ch13.scripted import REPLIES, TRANSCRIPT

MAX_ATTEMPTS = 2


def extract(model: FakeListChatModel, transcript: str, config: dict) -> Record:
    template = ChatPromptTemplate.from_messages([("system", prompts.EXTRACT_SYSTEM), ("human", prompts.EXTRACT_PROMPT)])
    parser = PydanticOutputParser(pydantic_object=Record)
    messages = template.format_messages(transcript=transcript, schema=schema_text())
    for _ in range(MAX_ATTEMPTS):
        reply = model.invoke(messages, config=config)
        try:
            return parser.invoke(reply, config=config)
        except OutputParserException as error:
            cause = str(error).split("Got: ")[-1].split("\n    For further")[0]
            messages += [AIMessage(reply.content), HumanMessage(prompts.REPAIR_PROMPT.format(error=cause))]
    raise ValueError(f"no valid record after {MAX_ATTEMPTS} attempts")


if __name__ == "__main__":
    capture = _Capture()
    record = extract(FakeListChatModel(responses=REPLIES), TRANSCRIPT, {"callbacks": [capture]})
    describe("langchain, own retry loop", capture.prompts)
    print(f"ibuprofen dose: {record.medications[2].dose!r}")
