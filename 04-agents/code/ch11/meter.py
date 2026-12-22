"""Count what each agent sends to the model: calls, tokens and the largest single prompt."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Sequence

from common import Message, Reply
from common.llm import Model


@dataclass
class Usage:
    name: str
    prompts: list[int] = field(default_factory=list)  # input tokens of each model call
    output_tokens: int = 0

    @property
    def calls(self) -> int:
        return len(self.prompts)

    @property
    def input_tokens(self) -> int:
        return sum(self.prompts)

    @property
    def largest_prompt(self) -> int:
        return max(self.prompts, default=0)


class Metered:
    """Wraps any model; works the same for the scripted and the live one."""

    def __init__(self, model: Model, name: str) -> None:
        self.model, self.usage = model, Usage(name)

    def chat(self, messages: Sequence[Message], system: str = "", tools: Any = None, max_tokens: int = 16000) -> Reply:
        reply = self.model.chat(messages, system=system, tools=tools, max_tokens=max_tokens)
        self.usage.prompts.append(reply.input_tokens)
        self.usage.output_tokens += reply.output_tokens
        return reply


def table(usages: Sequence[Usage]) -> str:
    rows = [f"  {'agent':<28}{'model calls':>12}{'input tokens':>14}{'output tokens':>15}{'largest prompt':>16}"]
    for u in usages:
        rows.append(f"  {u.name:<28}{u.calls:>12}{u.input_tokens:>14}{u.output_tokens:>15}{u.largest_prompt:>16}")
    if len(usages) > 1:
        rows.append(f"  {'total':<28}{sum(u.calls for u in usages):>12}{sum(u.input_tokens for u in usages):>14}"
                    f"{sum(u.output_tokens for u in usages):>15}{max(u.largest_prompt for u in usages):>16}")
    return "\n".join(rows)
