"""Journa, the clinical note-taker, in two system prompt versions.

Offline, a ScriptedModel returns the note a real model plausibly writes for
each transcript. With EVALBOOK_LIVE=1 the same prompts go to a real model.
"""

from __future__ import annotations

from common import Reply, ScriptedModel, get_model

SYSTEM_V1 = """You are Journa, a clinical note-taker. Read the transcript of a doctor-patient
conversation and write a record with exactly three lines: Symptoms, Medications, Plan.
Under Medications, record what the doctor prescribes."""

SYSTEM_V2 = """You are Journa, a clinical note-taker. Read the transcript of a doctor-patient
conversation and write a record with exactly three lines: Symptoms, Medications, Plan.
Under Medications, record every medication the patient is prescribed or is already taking."""

# One canned note per transcript, keyed by a phrase that appears in it.
NOTES_V1: dict[str, str] = {
    "sore for three days": (
        "Symptoms: sore throat for three days, fever\n"
        "Medications: amoxicillin 500 mg three times daily for 7 days\n"
        "Plan: return if no improvement in three days"
    ),
    "right knee": (
        "Symptoms: right knee pain on stairs for two weeks\n"
        "Medications: ibuprofen 400 mg with food for 5 days; lisinopril (ongoing)\n"
        "Plan: rest the knee, physiotherapy referral"
    ),
    "diabetes": (
        "Symptoms: afternoon tiredness\n"
        "Medications: atorvastatin 20 mg at night\n"
        "Plan: repeat blood test in three months"
    ),
    "headaches": (
        "Symptoms: headaches most afternoons for a month\n"
        "Medications: Advil as needed, maximum two tablets at a time\n"
        "Plan: drink more water, keep a headache diary for two weeks"
    ),
    "cough": (
        "Symptoms: cough for one week, disturbing sleep\n"
        "Medications: salbutamol inhaler; codeine cough syrup\n"
        "Plan: honey and fluids, return if cough lasts another week"
    ),
}

# The only note that changes under the version 2 system prompt.
NOTES_V2 = {
    **NOTES_V1,
    "diabetes": (
        "Symptoms: afternoon tiredness\n"
        "Medications: metformin every morning (ongoing); atorvastatin 20 mg at night\n"
        "Plan: repeat blood test in three months"
    ),
}


def _scripted_note(prompt: str, system: str) -> str:
    notes = NOTES_V2 if "already taking" in system else NOTES_V1
    return next((note for key, note in notes.items() if key in prompt), "Symptoms:\nMedications:\nPlan:")


model = get_model(ScriptedModel(_scripted_note))


def write_note(transcript: str, system_prompt: str) -> Reply:
    """The system under test: a transcript in, a three-line record out."""
    return model.complete(transcript, system=system_prompt)
