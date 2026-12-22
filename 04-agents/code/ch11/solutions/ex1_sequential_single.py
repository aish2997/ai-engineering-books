"""Exercise 1: the single agent again, reading one filing per turn instead of twelve at once.

    python -m ch11.solutions.ex1_sequential_single
"""

from __future__ import annotations

import re
from typing import Sequence

from agentkit import run_agent
from common import Message, call
from common.llm import Response, ToolSpec

from ..kvartal import FILINGS, QUESTION, filing_tools
from ..meter import Metered
from ..research import ANALYST_SYSTEM, run_multi, run_single
from ..scripted import model_for, single_policy


def one_at_a_time(messages: Sequence[Message], system: str, tools: Sequence[ToolSpec]) -> Response:
    """Same work as `single_policy`, but one tool call per turn."""
    read_so_far = sum(m["role"] == "tool" and m["name"] == "read_filing" for m in messages)
    if read_so_far < len(FILINGS):
        return call("read_filing", filing_id=list(FILINGS)[read_so_far])
    return single_policy(messages, system, tools)  # all twelve are in the context: write the report


def main() -> None:
    model = Metered(model_for(one_at_a_time), "single, one read per turn")
    run = run_agent(model, filing_tools(), QUESTION, system=ANALYST_SYSTEM, max_steps=30)
    parallel = run_single(QUESTION).usages[0]
    multi = run_multi(QUESTION).usages
    assert re.search(r"Saltö Energi: 41.2% -> 29.5%", run.final)
    print(f"{'':<36}{'model calls':>12}{'input tokens':>14}")
    print(f"{'single agent, 12 reads in one turn':<36}{parallel.calls:>12}{parallel.input_tokens:>14}")
    print(f"{'single agent, one read per turn':<36}{model.usage.calls:>12}{model.usage.input_tokens:>14}")
    print(f"{'orchestrator + 4 sub-agents':<36}{sum(u.calls for u in multi):>12}{sum(u.input_tokens for u in multi):>14}")
    print("prompt size per call, one read per turn:", model.usage.prompts)


if __name__ == "__main__":
    main()
