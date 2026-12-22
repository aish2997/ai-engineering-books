"""Case: the prototype Journa's team inherited. One request, five model calls.

Run from code/:  python -m ch13.case_prototype
The framework behaviour (how many calls, which prompts) is real. The replies
are scripted, including the flaw in the final record.
"""
from __future__ import annotations

import json
from typing import Any

import llama_index.core.instrumentation as instrument
from llama_index.core import Document, MockEmbedding, Settings, SummaryIndex
from llama_index.core.instrumentation.event_handlers.base import BaseEventHandler
from llama_index.core.instrumentation.events.base import BaseEvent
from llama_index.core.instrumentation.events.llm import LLMCompletionStartEvent
from llama_index.core.node_parser import SentenceSplitter

from ch13.llamaindex_version import ScriptedLLM
from ch13.schema import Record
from ch13.scripted import GOOD_RECORD, TRANSCRIPT
from common.llm import estimate_tokens

QUERY = "Extract the symptoms, medications and plan as a JSON object with keys symptoms, medications, plan."


def scripted_refine_replies() -> list[str]:
    """The record as it grows over five calls, each seeing one slice of the transcript."""
    good = json.loads(GOOD_RECORD)
    meds = {m["name"].split()[0]: m for m in good["medications"]}
    lisinopril_unrevised = {**meds["lisinopril"], "status": "continue"}  # the flaw: added to, never revised

    def record(symptoms: int, medications: list[dict], plan: int) -> str:
        return json.dumps({"symptoms": good["symptoms"][:symptoms], "medications": medications, "plan": good["plan"][:plan]})

    first_two = [meds["salbutamol"], lisinopril_unrevised, meds["ibuprofen"]]
    all_five = first_two + [meds["losartan"], meds["beclometasone"]]
    return [
        record(2, [meds["salbutamol"]], 0),  # slice 1: symptoms and the reliever inhaler
        record(2, first_two, 0),             # slice 2: lisinopril and ibuprofen appear
        record(2, first_two, 0),             # slice 3: the examination, nothing to add
        record(2, all_five, 2),              # slice 4: "stop the lisinopril" is here, and is missed
        record(2, all_five, 5),              # slice 5: the rest of the plan
    ]


class CallLog(BaseEventHandler):
    prompts: list[str] = []

    @classmethod
    def class_name(cls) -> str:
        return "CallLog"

    def handle(self, event: BaseEvent, **kwargs: Any) -> None:
        if isinstance(event, LLMCompletionStartEvent):
            self.prompts.append(event.prompt)


def build_engine(llm: ScriptedLLM):
    """What the prototype's author wrote. Each setting looks harmless on its own."""
    splitter = SentenceSplitter(chunk_size=160, chunk_overlap=20)  # sized for search over many documents
    index = SummaryIndex.from_documents([Document(text=TRANSCRIPT)], transformations=[splitter])
    return index.as_query_engine(llm=llm, response_mode="refine")


def main() -> None:
    Settings.embed_model = MockEmbedding(embed_dim=8)
    log = CallLog()
    instrument.get_dispatcher().add_event_handler(log)

    llm = ScriptedLLM(responses=scripted_refine_replies())
    record = Record.model_validate_json(str(build_engine(llm).query(QUERY)))

    for i, prompt in enumerate(log.prompts, 1):
        first_line = prompt.splitlines()[0]
        print(f"[call {i}] ~{estimate_tokens(prompt):>3} tokens  {first_line[:60]!r}")
    total = sum(estimate_tokens(p) for p in log.prompts)
    written = sum(estimate_tokens(r) for r in llm.responses)
    print(f"{len(log.prompts)} model calls, ~{total} input tokens, ~{written} output tokens\n")
    print(f"last lines of call 2:\n    " + "\n    ".join(log.prompts[1].splitlines()[-2:]))
    print("\nmedications in the final record:")
    for med in record.medications:
        print(f"  {med.status:<8} {med.name}")


if __name__ == "__main__":
    main()
