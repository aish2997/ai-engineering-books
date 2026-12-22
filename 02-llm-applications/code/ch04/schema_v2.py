"""The second schema: descriptions, an enum, a "not stated" value and evidence quotes."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

Frequency = Literal[
    "once_daily", "twice_daily", "three_times_daily", "four_times_daily", "as_needed", "not_stated"
]


class Medication(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(description="Drug name as said in the transcript, lower case.")
    dose: str | None = Field(
        description="Amount per administration with its unit, as said, e.g. '500 milligrams' or '5 millilitres'. "
        "null if no dose is said in the transcript."
    )
    dose_evidence: str | None = Field(
        description="Exact quote from the transcript that states the dose. null if dose is null."
    )
    frequency: Frequency = Field(description="How often it is taken. 'not_stated' if the transcript does not say.")
    frequency_evidence: str | None = Field(
        description="Exact quote from the transcript that states the frequency. null if frequency is 'not_stated'."
    )

    @model_validator(mode="after")
    def dose_needs_evidence(self) -> "Medication":
        if self.dose is not None and not self.dose_evidence:
            raise ValueError("dose is set but dose_evidence is empty; quote the transcript or set dose to null")
        return self


class Record(BaseModel):
    model_config = ConfigDict(extra="forbid")

    symptoms: list[str] = Field(description="Each symptom the patient or carer reports, as a short phrase.")
    medications: list[Medication] = Field(
        description="Every medication the patient takes or is told to take after this visit."
    )
    plan: str = Field(description="What the doctor asks the patient to do, in one or two sentences.")
    follow_up: str | None = Field(
        description="When the doctor wants to see the patient again, as said, e.g. 'two weeks'. "
        "null if no routine follow-up is arranged."
    )


if __name__ == "__main__":
    import json

    print(json.dumps(Medication.model_json_schema(), indent=2))
