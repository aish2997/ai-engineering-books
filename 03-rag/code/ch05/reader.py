"""An offline reader for fee questions.

It answers "What is the monthly fee for <service> in contract year <n>?"
the way a careful reader of the source would: find the row for the
service, then line its values up with the year columns.

* If the source holds a Markdown table, the columns are explicit, so an
  empty cell is read as empty.
* If the source holds only a flattened line of text, the only alignment
  left is position: first number under the first year, second number under
  the second. When a cell was empty in the original, that alignment is
  wrong, and nothing in the text says so.

A real model reads far better than this and meets the same wall: the
flattened text does not contain the information.
"""

from __future__ import annotations

import re
from typing import Sequence

from common.llm import Message, ScriptedModel, ToolSpec

_SOURCE = re.compile(r'<source id="([^"]+)" title="([^"]*)">\n(.*?)\n</source>', re.S)
_QUESTION = re.compile(r"monthly fee for (?:the )?(.+?) in (?:contract )?year (\d)", re.I)


def _row_values(body: str, service: str) -> tuple[list[str], bool] | None:
    """The values on the service's row, and whether the columns were explicit."""
    for line in body.splitlines():
        if service.lower() not in line.lower():
            continue
        if "|" in line:
            cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
            return [re.sub(r"\s*\[\^\d+\]", "", cell) for cell in cells[1:]], True
        rest = line[line.lower().index(service.lower()) + len(service):]
        numbers = re.findall(r"\d[\d,]*", rest)
        if numbers:
            return numbers, False
    return None


def fee_reader(name: str = "fee-reader") -> ScriptedModel:
    def policy(messages: Sequence[Message], system: str, tools: Sequence[ToolSpec]) -> str:
        prompt = str(messages[-1]["content"])
        asked = _QUESTION.search(prompt.rsplit("Question:", 1)[-1])
        if not asked:
            return "I don't know."
        service, year = asked.group(1).strip(), int(asked.group(2))
        for source_id, _title, body in _SOURCE.findall(prompt):
            if "Year 1" not in body:
                continue
            found = _row_values(body, service)
            if found is None:
                continue
            values, explicit = found
            if year > len(values):
                return "I don't know."
            if not values[year - 1]:
                return f"{service} is not provided in Year {year}. [{source_id}]"
            return f"The monthly fee for {service} in Year {year} is EUR {values[year - 1]}. [{source_id}]"
        return "I don't know."

    return ScriptedModel(policy, name=name)
