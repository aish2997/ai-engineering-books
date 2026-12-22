"""Run from the code/ folder:  python -m pytest ch11 -q"""

import pytest

from .confirm import Unconfirmed, build_review, finalise, load_decisions
from .correct import correct
from .extract import differences, extract, load_gold
from .transcribe import transcribe
from .transcript import Segment, load, load_vocabulary
from .wer import align, normalise, speaker_errors, word_error_rate


def test_wer_counts_each_kind_of_error():
    a = align("take two tablets every single morning".split(), "take to tablets single morning please".split())
    assert (a.substitutions, a.deletions, a.insertions) == (1, 1, 1)
    assert a.wer == 3 / 6


def test_normalise_splits_hyphens_and_drops_punctuation():
    assert normalise("Twenty-five milligrams, please.") == ["twenty", "five", "milligrams", "please"]


def test_identical_transcripts_have_zero_error():
    reference = load("reference.txt")
    assert word_error_rate(reference, reference).wer == 0
    assert speaker_errors(reference, reference)[0] == 0


def test_correction_fixes_names_and_touches_nothing_else():
    raw = transcribe("consult.wav")
    corrected, log = correct(raw, load_vocabulary())
    assert [(c.heard, c.replaced_with) for c in log] == [("met forming", "metformin"), ("hydroxy zeen", "hydroxyzine")]
    assert sum(a.text != b.text for a, b in zip(raw, corrected)) == 2


def test_correction_leaves_ordinary_words_alone():
    segment = Segment(0, "PATIENT", "Every morning I take my medicines after breakfast.")
    assert correct([segment], load_vocabulary())[0][0].text == segment.text


def test_raw_pipeline_puts_the_wrong_medicine_in_the_record():
    problems = differences(extract(transcribe("consult.wav")), load_gold())
    assert "name: 'hydroxychloroquine', should be 'hydroxyzine'" in problems


def test_wrong_name_is_flagged_for_review():
    raw = transcribe("consult.wav")
    flags = [f for item in build_review(extract(raw), raw, []) for f in item.flags]
    assert any("hydroxychloroquine" in f for f in flags)


def test_record_cannot_be_finalised_without_every_decision():
    segments, _ = correct(transcribe("consult.wav"), load_vocabulary())
    record = extract(segments)
    with pytest.raises(Unconfirmed):
        finalise(record, {})
    assert differences(finalise(record, load_decisions()), load_gold()) == []
