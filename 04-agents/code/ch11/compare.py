"""One question, answered by one agent and by an orchestrator with four sub-agents.

    python -m ch11.compare
"""

from __future__ import annotations

from .kvartal import QUESTION
from .meter import table
from .research import Result, run_multi, run_single

SECONDS_PER_MODEL_CALL = 8  # an assumed figure, to turn call counts into rough waiting time


def critical_path(result: Result, parallel: bool) -> int:
    """Model calls that happen one after another, so that their times add up."""
    orchestrator, readers = result.usages[0], result.usages[1:]
    if not readers:
        return orchestrator.calls
    reader_calls = [u.calls for u in readers]
    return orchestrator.calls + (max(reader_calls) if parallel else sum(reader_calls))


def main() -> None:
    print("question:", QUESTION, "\n")
    single = run_single(QUESTION)
    print("ONE AGENT")
    print(table(single.usages))
    print(single.final, "\n")

    multi = run_multi(QUESTION)
    print("ORCHESTRATOR + 4 SUB-AGENTS")
    print(table(multi.usages))
    print(multi.final, "\n")

    s_in, m_in = single.usages[0].input_tokens, sum(u.input_tokens for u in multi.usages)
    print(f"same answer: {single.final == multi.final}")
    print(f"input tokens: {m_in} against {s_in}, {m_in / s_in:.1f} times as many")
    print(f"largest prompt: orchestrator {multi.usages[0].largest_prompt}, single agent {single.usages[0].largest_prompt}")
    for label, result, parallel in (("one agent", single, False), ("sub-agents in sequence", multi, False), ("sub-agents in parallel", multi, True)):
        calls = critical_path(result, parallel)
        print(f"model calls end to end, {label}: {calls} (about {calls * SECONDS_PER_MODEL_CALL}s at {SECONDS_PER_MODEL_CALL}s a call)")


if __name__ == "__main__":
    main()
