"""The three replies every offline version of the feature receives, in order.

1. A record with one flaw a real model also produces: `null` where the schema
   wants a string (the patient did not know the ibuprofen strength).
2. The corrected record, after the validation error is sent back.
3. The answer to the follow-up question.
"""
import json
from pathlib import Path

TRANSCRIPT = (Path(__file__).parent / "data" / "transcript.txt").read_text()
QUESTION = "When should the patient seek help before the follow-up appointment?"

_GOOD = {
    "symptoms": ["dry cough for two weeks, worse at night", "wheeze on climbing stairs"],
    "medications": [
        {"name": "salbutamol inhaler", "dose": "two puffs", "frequency": "when needed", "status": "continue"},
        {"name": "lisinopril", "dose": "10 mg", "frequency": "every morning", "status": "stop"},
        {"name": "ibuprofen", "dose": "not stated", "frequency": "occasionally, not every day", "status": "continue"},
        {"name": "losartan", "dose": "50 mg", "frequency": "once a day", "status": "start"},
        {"name": "beclometasone inhaler", "dose": "100 micrograms, two puffs", "frequency": "twice a day", "status": "start"},
    ],
    "plan": [
        "stop lisinopril and start losartan",
        "start beclometasone preventer inhaler; rinse mouth after use",
        "prefer paracetamol to ibuprofen for knee pain",
        "peak flow diary morning and evening for two weeks",
        "review in two weeks with diary; check blood pressure",
    ],
}
_BAD = json.loads(json.dumps(_GOOD))
_BAD["medications"][2]["dose"] = None

BAD_RECORD = json.dumps(_BAD, indent=1)
GOOD_RECORD = json.dumps(_GOOD, indent=1)
ANSWER = (
    "The same day, if they are breathless at rest, if the salbutamol inhaler is not helping, "
    "or if they need it more often than every four hours."
)
REPLIES = [BAD_RECORD, GOOD_RECORD, ANSWER]
