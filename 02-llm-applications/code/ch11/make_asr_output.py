"""Build the prepared speech-to-text output from the reference transcript.

python -m ch11.make_asr_output

No speech recogniser runs in this book. This script applies a fixed list of
edits to the human-checked transcript to produce what a recogniser might
plausibly return: dropped fillers, split words, two misheard medicine names
and two speaker mistakes. `ch11.transcribe` then serves the result.
"""

from __future__ import annotations

from .transcript import DATA, load, render

# (timestamp, text in the reference, text the recogniser "heard")
SUBSTITUTIONS = [
    ("00:10", "Um, mostly fine", "Mostly fine"),
    ("00:21", "Both forearms", "Both four arms"),
    ("00:50", "the metformin, five hundred", "the met forming, five hundred"),
    ("01:15", "Well, my knee", "My knee"),
    ("04:20", "fortnight", "fort night"),
    ("04:30", "I'm going to prescribe hydroxyzine", "I'm gonna prescribe hydroxy zeen"),
    ("05:13", "physiotherapy", "physio therapy"),
    ("07:42", "I'm also going to", "I'm also gonna"),
    ("11:38", "no naproxen", "know naproxen"),
]
# Short turns that the recogniser attached to the previous speaker.
MERGED_INTO_PREVIOUS = ["04:39", "04:51"]


def main() -> None:
    segments = load("reference.txt")
    for timestamp, old, new in SUBSTITUTIONS:
        segment = next(s for s in segments if s.timestamp == timestamp)
        assert old in segment.text, (timestamp, old)
        segment.text = segment.text.replace(old, new)
    out = []
    for segment in segments:
        if segment.timestamp in MERGED_INTO_PREVIOUS:
            out[-1].text += " " + segment.text
        else:
            out.append(segment)
    (DATA / "asr_output.txt").write_text(render(out) + "\n")
    print(f"wrote {len(out)} segments to ch11/data/asr_output.txt (reference has {len(segments)})")


if __name__ == "__main__":
    main()
