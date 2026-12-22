"""The feature on the book's model interface, through the thin wrapper.

Run from code/:  python -m ch13.plain_version
"""
from __future__ import annotations

from pydantic import ValidationError

from ch13 import prompts
from ch13.schema import Record, describe_errors, schema_text
from ch13.scripted import QUESTION, REPLIES, TRANSCRIPT
from ch13.thin import Client
from common.llm import ScriptedModel, assistant, get_model, user

MAX_ATTEMPTS = 2


def extract(client: Client, transcript: str) -> Record:
    messages = [user(prompts.EXTRACT_PROMPT.format(transcript=transcript, schema=schema_text()))]
    for _ in range(MAX_ATTEMPTS):
        reply = client.call("extract", messages, system=prompts.EXTRACT_SYSTEM)
        try:
            return Record.model_validate_json(reply.text)
        except ValidationError as error:
            # Show the model its own reply and what was wrong with it.
            messages += [assistant(reply), user(prompts.REPAIR_PROMPT.format(error=describe_errors(error)))]
    raise ValueError(f"no valid record after {MAX_ATTEMPTS} attempts")


def answer(client: Client, transcript: str, question: str) -> str:
    prompt = prompts.ANSWER_PROMPT.format(transcript=transcript, question=question)
    return client.call("answer", [user(prompt)], system=prompts.ANSWER_SYSTEM).text


def print_result(record: Record, reply: str) -> None:
    print(f"\nsymptoms: {record.symptoms}")
    for med in record.medications:
        print(f"  {med.status:<8} {med.name:<22} {med.dose:<26} {med.frequency}")
    print(f"plan: {len(record.plan)} items")
    print(f"\nQ: {QUESTION}\nA: {reply}")


def main() -> None:
    client = Client(get_model(ScriptedModel.replay(REPLIES)))
    record = extract(client, TRANSCRIPT)
    reply = answer(client, TRANSCRIPT, QUESTION)
    print_result(record, reply)
    print(f"\n{client.usage()}")


if __name__ == "__main__":
    main()
