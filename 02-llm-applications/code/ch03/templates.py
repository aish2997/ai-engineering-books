"""Prompt templates kept as files: load, look up by label or version, render."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

PROMPTS = Path(__file__).parent / "prompts"
USER_MARKER = "=== user ==="
VARIABLE = re.compile(r"\{\{(\w+)\}\}")


@dataclass(frozen=True)
class PromptTemplate:
    name: str
    version: int
    system: str  # template for the system prompt
    user: str  # template for the user message

    def variables(self) -> set[str]:
        return set(VARIABLE.findall(self.system + self.user))

    def render(self, **values: str) -> tuple[str, str]:
        """Fill in the variables and return (system prompt, user message)."""
        missing = self.variables() - values.keys()
        unused = values.keys() - self.variables()
        if missing or unused:
            raise ValueError(f"{self.name} v{self.version}: missing {sorted(missing)}, unused {sorted(unused)}")

        def fill(text: str) -> str:
            return VARIABLE.sub(lambda m: values[m.group(1)], text)

        return fill(self.system), fill(self.user)


def load(name: str, version: int) -> PromptTemplate:
    text = (PROMPTS / f"{name}_v{version}.txt").read_text()
    system, _, user = text.partition(USER_MARKER)
    return PromptTemplate(name, version, system.strip(), user.strip())


def get_prompt(name: str, label: str = "production", version: int | None = None) -> PromptTemplate:
    """Fetch a prompt by label ("production", "staging") or by exact version."""
    if version is None:
        labels = json.loads((PROMPTS / "labels.json").read_text())
        version = labels[name][label]
    return load(name, version)


def policy() -> str:
    return (PROMPTS / "policy.txt").read_text().strip()
