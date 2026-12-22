"""Stage 2 of the pipeline: speech to text. THIS IS A STAND-IN.

A real implementation sends the audio file to a speech-to-text service and
gets back segments with speakers and timestamps. Offline we cannot do that, so
`transcribe` ignores the audio and returns a prepared transcript that contains
the kinds of error a recogniser makes. Everything downstream of this function
is real code operating on that text.
"""

from __future__ import annotations

from .transcript import Segment, load


def transcribe(audio_path: str) -> list[Segment]:
    return load("asr_output.txt")
