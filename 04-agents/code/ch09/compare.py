"""Run the same three scenarios through all five versions and compare them.

Run from the code/ folder:  python -m ch09.compare
"""

from __future__ import annotations

import logging
from importlib import metadata
from pathlib import Path
from types import ModuleType

from ch09 import own_loop, with_adk, with_agent_framework, with_langgraph, with_pydantic_ai
from ch09.helpline_case import SCENARIOS, Outcome
from worlds.helpline import HelplineWorld

VERSIONS: list[tuple[str, ModuleType, str | None]] = [
    ("own loop (agentkit)", own_loop, None),
    ("LangGraph", with_langgraph, "langgraph"),
    ("Pydantic AI", with_pydantic_ai, "pydantic-ai-slim"),
    ("Google ADK", with_adk, "google-adk"),
    ("Microsoft Agent Framework", with_agent_framework, "agent-framework-core"),
]


def code_lines(module: ModuleType) -> tuple[int, int]:
    """Lines of code in (the agent, the offline model adapter): no blanks, comments, imports or docstring."""
    source = Path(module.__file__).read_text().split('"""', 2)[2]
    agent_part, _, offline_part = source.partition("# --- offline")
    skip = ("#", "from ", "import ", "os.environ")
    count = lambda text: sum(1 for line in text.splitlines()[1:] if line.strip() and not line.strip().startswith(skip))
    return count("\n" + agent_part), count(offline_part)


def signature(outcome: Outcome) -> tuple:
    return ([(name, args, err) for name, args, err in outcome.calls], outcome.final, outcome.refunds, outcome.escalations)


if __name__ == "__main__":
    logging.disable(logging.CRITICAL)
    baseline = [own_loop.run(task, w).with_world(w) for _, task in SCENARIOS for w in [HelplineWorld()]]
    print(f"{'version':<27}{'package version':<17}{'agent lines':>12}{'fake-model lines':>18}   same result as own loop")
    for label, module, package in VERSIONS:
        outcomes = [module.run(task, w).with_world(w) for _, task in SCENARIOS for w in [HelplineWorld()]]
        same = sum(signature(a) == signature(b) for a, b in zip(outcomes, baseline))
        agent_lines, offline_lines = code_lines(module)
        version = metadata.version(package) if package else "-"
        print(f"{label:<27}{version:<17}{agent_lines:>12}{offline_lines:>18}   {same}/{len(SCENARIOS)} scenarios")
