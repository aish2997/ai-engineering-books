"""Exercise 1: a wrapper that caps the result of any tool, applied to the verbose tools.

Run from the code/ folder:  python -m ch07.solutions.ex1_cap_any_tool
"""

from __future__ import annotations

from dataclasses import replace

from agentkit import Tool
from common import estimate_tokens, get_model

from ..buildr import TASK, BuildrWorld, buildr_model
from ..loop import run_with_context


def capped(tool: Tool, max_tokens: int) -> Tool:
    """The same tool, with long results cut to `max_tokens` and a note saying so."""

    def fn(**args: object) -> str:
        result = str(tool.fn(**args))
        if estimate_tokens(result) <= max_tokens:
            return result
        kept = result[: max_tokens * 4]
        return f"{kept}\n[result cut: {estimate_tokens(result):,} tokens, first {max_tokens:,} shown. Ask for a narrower slice.]"

    return replace(tool, fn=fn)


def main() -> None:
    print(f"{'cap per result':>15} {'largest request':>16} {'input tokens, whole run':>24}  finance rule")
    for cap in (None, 2000, 1000, 500):
        with BuildrWorld(lean=False) as world:
            tools = world.tools() if cap is None else [capped(t, cap) for t in world.tools()]
            out = run_with_context(get_model(buildr_model()), tools, TASK, system=world.system_prompt())
            rule = "BROKEN" if world.uses_float_for_money() else "kept"
            print(f"{cap or 'none':>15} {out.peak:>16,} {out.total_input:>24,}  {rule}")
    print("\nA blunt cap helps, but it keeps the first tokens of a test log, which are the passing tests.")
    print("The lean run_tests keeps the failures instead. Cut by meaning where you can; cap as a backstop.")


if __name__ == "__main__":
    main()
