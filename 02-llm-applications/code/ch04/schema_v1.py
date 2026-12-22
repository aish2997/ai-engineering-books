"""The first schema for a Journa record: the right shape, nothing more."""

from pydantic import BaseModel


class Medication(BaseModel):
    name: str
    dose: str
    frequency: str


class Record(BaseModel):
    symptoms: list[str]
    medications: list[Medication]
    plan: str


if __name__ == "__main__":
    import json

    print(json.dumps(Record.model_json_schema(), indent=2))
