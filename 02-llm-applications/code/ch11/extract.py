"""Stage 4: transcript to structured record.  python -m ch11.extract

The model is scripted. It reads the transcript it is given and behaves the way
a capable model plausibly would: it quietly turns "met forming" into
"metformin", it guesses when a medicine name is garbled, and it believes the
speaker labels. A live model would get some of these right some of the time,
which is the problem: nothing in its output tells you which.
"""

from __future__ import annotations

import json
from typing import Literal, Sequence

from pydantic import BaseModel

from common import Message, Model, ScriptedModel, ToolSpec, get_model

from .transcribe import transcribe
from .transcript import DATA, Segment, parse, render

SYSTEM = """You turn a transcript of a doctor-patient consultation into a medical record.
The transcript was produced by speech recognition and may contain errors.
List every medicine discussed. For each one give the name, dose, frequency and status
(continue, new, changed or stop). Use "not stated" when the doctor did not say.
For each medicine copy the transcript lines that support it, word for word, into "evidence".
Reply with JSON only: {"allergies": [...], "medications": [{"name", "dose", "frequency", "status", "evidence"}]}"""


class Medication(BaseModel):
    name: str
    dose: str
    frequency: str
    status: Literal["continue", "new", "changed", "stop"]
    evidence: list[str] = []


class Record(BaseModel):
    allergies: list[str]
    medications: list[Medication]


def _scripted(messages: Sequence[Message], system: str, tools: Sequence[ToolSpec]) -> str:
    segments = parse(messages[-1]["content"])

    def said(phrase: str, speaker: str = "DOCTOR") -> str:
        return next((s.text for s in segments if s.speaker == speaker and phrase in s.text), "")

    medications = [
        # "met forming" becomes "metformin" without comment.
        {"name": "metformin", "dose": "500 mg", "frequency": "twice a day", "status": "continue",
         "evidence": [said("five hundred milligrams")]},
        {"name": "lisinopril", "dose": "20 mg", "frequency": "once a day", "status": "changed",
         "evidence": [said("from ten to twenty")]},
        {"name": "naproxen", "dose": "not stated", "frequency": "not stated", "status": "stop",
         "evidence": [said("stop the naproxen")]},
    ]
    prescribing, night = said("twenty-five milligrams"), said("One tablet at night")
    # A garbled name gets "repaired" to a medicine the model knows well: the wrong one.
    name = "hydroxyzine" if "hydroxyzine" in prescribing else "hydroxychloroquine"
    # If the patient's question is labelled as the doctor's words, it reads as an instruction.
    frequency = "one tablet at night, a second if the itching is bad" if "second one" in night else "one tablet at night"
    medications.append({"name": name, "dose": "25 mg", "frequency": frequency, "status": "new",
                        "evidence": [prescribing, night]})
    medications.append({"name": "paracetamol", "dose": "not stated", "frequency": "when needed", "status": "new",
                        "evidence": [said("Paracetamol when you need it")]})
    return json.dumps({"allergies": ["penicillin"], "medications": medications})


def default_model() -> Model:
    return get_model(ScriptedModel(_scripted, name="scripted-extractor"))


def extract(segments: list[Segment], model: Model | None = None) -> Record:
    reply = (model or default_model()).complete(render(segments), system=SYSTEM)
    return Record.model_validate_json(reply.text)


def load_gold() -> Record:
    return Record.model_validate_json((DATA / "gold_record.json").read_text())


def differences(record: Record, gold: Record) -> list[str]:
    """Every way the medication list differs from the reviewed record."""
    expected = {m.name: m for m in gold.medications}
    found = {m.name: m for m in record.medications}
    # Pair by name where possible; pair what is left over in order, as a wrong name.
    pairs = [(found[name], want) for name, want in expected.items() if name in found]
    spare_found = [m for m in record.medications if m.name not in expected]
    spare_expected = [m for m in gold.medications if m.name not in found]
    problems = []
    for got, want in list(zip(spare_found, spare_expected)):
        problems.append(f"name: {got.name!r}, should be {want.name!r}")
        pairs.append((got, want))
    problems += [f"missing: {m.name}" for m in spare_expected[len(spare_found):]]
    problems += [f"not in the consultation: {m.name}" for m in spare_found[len(spare_expected):]]
    for got, want in pairs:
        for field in ("dose", "frequency", "status"):
            if getattr(got, field) != getattr(want, field):
                problems.append(f"{want.name} {field}: {getattr(got, field)!r}, should be {getattr(want, field)!r}")
    return problems


def print_record(record: Record) -> None:
    print(f"  allergies: {', '.join(record.allergies)}")
    for m in record.medications:
        print(f"  {m.status:<8} {m.name:<19} {m.dose:<11} {m.frequency}")


def main() -> None:
    record = extract(transcribe("consult.wav"))
    print("record extracted from the raw transcript")
    print_record(record)
    print("compared with the record the clinician signed off:")
    for problem in differences(record, load_gold()):
        print(f"  {problem}")


if __name__ == "__main__":
    main()
