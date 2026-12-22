"""The offline stand-in for the model in chapter 4.

It recognises which transcript and which task a prompt contains and returns a
prepared reply. Replies are listed per attempt: the first is what the model
says to the original prompt, the next is what it says after one repair
message, and so on. The flaws are deliberate.
"""

from __future__ import annotations

import json
import re
from typing import Sequence

from common import Message, ScriptedModel, ToolSpec


def _j(obj: dict) -> str:
    return json.dumps(obj, indent=2)


# --- version 1 prompt: JSON described in words ------------------------------

_V1_1041 = {
    "symptoms": ["sore throat", "dry cough", "mild fever"],
    "medications": [{"name": "paracetamol", "dose": "500 mg", "frequency": "four times a day"}],
    "plan": "Rest, fluids, work from home until the fever is gone. Return if the fever lasts more than three more days or breathing becomes difficult.",
}
_V1_1042 = {
    "symptoms": ["morning headaches", "ankle swelling"],
    "medications": [
        {"name": "amlodipine", "dose": "5 mg", "frequency": "once a day"},
        {"name": "hydrochlorothiazide", "dose": "12.5 mg", "frequency": "once a day in the morning"},
    ],
}
_V1_1042_PLAN = "Continue the blood pressure diary, blood test for kidney function and potassium next week, review in two weeks."
_V1_1043_PLAN = "Finish the full antibiotic course. Return if no better in 48 hours or if the fever goes above 39.5."
_V1_1043_SYMPTOMS = ["right ear pain", "fever", "poor sleep", "runny nose"]
_V1_1044 = {
    "symptoms": ["right knee pain", "swelling after running", "morning stiffness"],
    "medications": [
        {"name": "omeprazole", "dose": "20 mg", "frequency": "once a day"},
        {"name": "ibuprofen", "dose": "400 mg", "frequency": "three times a day with food"},
    ],
    "plan": "No running for two weeks, ice after activity, physiotherapy referral, X-ray if not improving, review in four weeks.",
}

V1_REPLIES: dict[str, list[str]] = {
    # Valid JSON, wrapped in prose and a code fence.
    "J-1041": [
        "Here is the structured record for this consultation:\n\n```json\n"
        + _j(_V1_1041)
        + "\n```\n\nLet me know if you would like any changes."
    ],
    # First reply leaves out "plan".
    "J-1042": [_j(_V1_1042), _j({**_V1_1042, "plan": _V1_1042_PLAN})],
    # Wrong types, then one error left, then a value made up to satisfy the schema.
    "J-1043": [
        _j({
            "symptoms": "right ear pain, fever, poor sleep, runny nose",
            "medications": [
                {"name": "amoxicillin", "dose": 5, "frequency": "three times a day"},
                {"name": "ibuprofen", "dose": None, "frequency": "as needed"},
            ],
            "plan": _V1_1043_PLAN,
        }),
        _j({
            "symptoms": _V1_1043_SYMPTOMS,
            "medications": [
                {"name": "amoxicillin", "dose": "5 ml", "frequency": "three times a day"},
                {"name": "ibuprofen", "dose": None, "frequency": "as needed"},
            ],
            "plan": _V1_1043_PLAN,
        }),
        _j({
            "symptoms": _V1_1043_SYMPTOMS,
            "medications": [
                {"name": "amoxicillin", "dose": "5 ml", "frequency": "three times a day"},
                {"name": "ibuprofen", "dose": "100 mg", "frequency": "as needed"},
            ],
            "plan": _V1_1043_PLAN,
        }),
    ],
    # Valid at once, with a dose and a frequency nobody said.
    "J-1044": [_j(_V1_1044)],
}  # fmt: skip

# --- version 2 prompt: schema with evidence quotes and null ------------------


def _med(name: str, dose: str | None, dose_ev: str | None, freq: str, freq_ev: str | None) -> dict:
    return {"name": name, "dose": dose, "dose_evidence": dose_ev, "frequency": freq, "frequency_evidence": freq_ev}


def _v2_1042(second_frequency: str) -> dict:
    return {
        "symptoms": ["morning headaches", "ankle swelling"],
        "medications": [
            # The quote is real, but the model read the old dose out of it.
            _med("amlodipine", "5 milligrams", "increase the amlodipine from 5 to 10 milligrams", "once_daily", "still once a day"),
            _med("hydrochlorothiazide", "12.5 milligrams", "hydrochlorothiazide, 12.5 milligrams, once a day in the morning", second_frequency, "once a day in the morning"),
        ],
        "plan": _V1_1042_PLAN,
        "follow_up": "two weeks",
    }  # fmt: skip


V2_REPLIES: dict[str, list[str]] = {
    "J-1041": [
        _j({
            "symptoms": _V1_1041["symptoms"],
            "medications": [_med("paracetamol", "500 milligrams", "take paracetamol, 500 milligrams, four times a day", "four_times_daily", "four times a day for the next three days")],
            "plan": _V1_1041["plan"],
            "follow_up": None,
        })
    ],
    # First reply uses a frequency that is not in the enum.
    "J-1042": [_j(_v2_1042("once a day")), _j(_v2_1042("once_daily"))],
    # The ibuprofen dose and its "quote" are both made up.
    "J-1043": [
        _j({
            "symptoms": _V1_1043_SYMPTOMS,
            "medications": [
                _med("amoxicillin", "5 millilitres", "Give her 5 millilitres three times a day for seven days", "three_times_daily", "three times a day for seven days"),
                _med("ibuprofen", "5 millilitres", "Give her 5 millilitres of ibuprofen when she's uncomfortable", "as_needed", "Give her the ibuprofen when she's uncomfortable"),
            ],
            "plan": _V1_1043_PLAN,
            "follow_up": None,
        })
    ],
    "J-1044": [
        _j({
            "symptoms": _V1_1044["symptoms"],
            "medications": [
                _med("omeprazole", "20 milligrams", "Just omeprazole, 20 milligrams once a day, for reflux", "once_daily", "20 milligrams once a day"),
                _med("ibuprofen", None, None, "as_needed", "take ibuprofen with food when it's bad"),
            ],
            "plan": _V1_1044["plan"],
            "follow_up": "four weeks",
        })
    ],
}  # fmt: skip

# --- classification: one field ------------------------------------------------

VISIT_REPLIES: dict[str, list[str]] = {
    "J-1041": ['{"visit_type": "new_problem"}'],
    "J-1042": ['{"visit_type": "Follow-up visit"}', '{"visit_type": "follow_up"}'],
    "J-1043": ['{"visit_type": "new_problem"}'],
    "J-1044": ['{"visit_type": "new_problem"}'],
}


def _policy(messages: Sequence[Message], system: str, tools: Sequence[ToolSpec]) -> str:
    prompt = str(messages[0]["content"])
    found = re.search(r"Consultation (J-\d+)", prompt)
    if not found:
        return "I can't find a transcript in that message."
    if '"visit_type"' in prompt:
        replies = VISIT_REPLIES
    elif "dose_evidence" in prompt:
        replies = V2_REPLIES
    else:
        replies = V1_REPLIES
    attempts = replies.get(found.group(1))
    if attempts is None:
        return "I can't find a transcript in that message."
    repairs_so_far = sum(1 for m in messages if m["role"] == "assistant")
    return attempts[min(repairs_so_far, len(attempts) - 1)]


def scripted_journa() -> ScriptedModel:
    return ScriptedModel(_policy, name="scripted-journa")
