"""    python -m pytest ch04 -q"""

import pytest
from pydantic import BaseModel

from common import Reply, ScriptedModel

from .evidence import verify
from .extract_v2 import extract_v2
from .normalise import normalise_dose
from .scripted_journa import scripted_journa
from .structured import StructuredOutputError, TruncatedOutput, ask_structured, extract_json
from .transcripts import load_transcript


class Point(BaseModel):
    x: int
    y: int


def test_extract_json_drops_prose_and_fences():
    assert extract_json('Sure!\n```json\n{"x": 1, "y": 2}\n```\nDone.') == '{"x": 1, "y": 2}'


def test_repair_succeeds_on_the_second_call():
    model = ScriptedModel.replay(['{"x": 1}', '{"x": 1, "y": 2}'])
    assert ask_structured(model, "a point", Point) == Point(x=1, y=2)
    assert len(model.calls) == 2
    assert "y: Field required" in model.calls[1]["messages"][-1]["content"]


def test_attempts_are_capped():
    model = ScriptedModel.replay(["not json"] * 10)
    with pytest.raises(StructuredOutputError):
        ask_structured(model, "a point", Point, max_attempts=3)
    assert len(model.calls) == 3


def test_truncated_reply_is_not_retried():
    model = ScriptedModel.replay([Reply(text='{"x": 1, "y"', stop_reason="max_tokens")])
    with pytest.raises(TruncatedOutput):
        ask_structured(model, "a point", Point)
    assert len(model.calls) == 1


def test_made_up_quote_is_caught():
    transcript = load_transcript("J-1043")
    record, review = verify(extract_v2(scripted_journa(), transcript), transcript)
    ibuprofen = next(m for m in record.medications if m.name == "ibuprofen")
    assert ibuprofen.dose is None and len(review) == 1


def test_dose_units():
    assert normalise_dose("0.5 g") == normalise_dose("500 milligrams") == "500 mg"
