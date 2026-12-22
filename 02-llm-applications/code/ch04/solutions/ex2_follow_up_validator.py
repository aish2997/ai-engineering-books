"""Exercise 2: reject a follow-up the code cannot turn into a date, so the repair loop can fix it.

    python -m ch04.solutions.ex2_follow_up_validator
"""

from datetime import date

from pydantic import ValidationError, field_validator

from common import ScriptedModel

from .. import schema_v2
from ..normalise import resolve_follow_up
from ..structured import ask_structured


class Record(schema_v2.Record):
    @field_validator("follow_up")
    @classmethod
    def follow_up_is_resolvable(cls, value: str | None) -> str | None:
        if value is not None and resolve_follow_up(value, date(2026, 1, 1)) is None:
            raise ValueError("write the follow-up as a number of days or weeks, e.g. '2 weeks', or null")
        return value


BASE = {"symptoms": ["cough"], "medications": [], "plan": "Rest."}

if __name__ == "__main__":
    for value in ["two weeks", "10 days", None, "a fortnight or so"]:
        try:
            Record(**BASE, follow_up=value)
            print(f"{value!r}: accepted")
        except ValidationError as error:
            print(f"{value!r}: rejected: {error.errors()[0]['msg']}")

    import json

    model = ScriptedModel.replay([json.dumps({**BASE, "follow_up": "a fortnight or so"}), json.dumps({**BASE, "follow_up": "2 weeks"})])
    record = ask_structured(model, "Extract the record.", Record)
    print(f"after repair: follow_up={record.follow_up!r} in {len(model.calls)} calls")
