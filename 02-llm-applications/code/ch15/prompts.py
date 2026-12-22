"""Prompt templates live in files, one per version, and are loaded by name.

`load("qa", "v2")` reads prompts/qa_v2.txt. The id ("qa@v2") and a short hash
of the file's contents go into every log line, so an answer can be traced to
the exact wording that produced it.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from string import Template

PROMPTS = Path(__file__).parent / "prompts"


@dataclass(frozen=True)
class Prompt:
    name: str
    version: str
    template: Template
    sha: str

    @property
    def id(self) -> str:
        return f"{self.name}@{self.version}"

    def render(self, **values: str) -> str:
        # substitute() raises KeyError on a missing variable, which is what you want.
        return self.template.substitute(**values).strip()


@lru_cache
def load(name: str, version: str) -> Prompt:
    text = (PROMPTS / f"{name}_{version}.txt").read_text()
    return Prompt(name, version, Template(text), hashlib.sha256(text.encode()).hexdigest()[:8])


if __name__ == "__main__":
    for path in sorted(PROMPTS.glob("*.txt")):
        name, version = path.stem.rsplit("_", 1)
        p = load(name, version)
        print(f"{p.id:<12} sha {p.sha}  variables: {sorted(set(p.template.get_identifiers()))}")
