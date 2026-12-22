"""Apply the fixes one at a time and measure each.

Run from the code/ folder:  python -m ch07.fixes
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from common import get_model

from .buildr import TASK, BuildrWorld, buildr_model
from .context import NAIVE_INSTRUCTIONS, STRUCTURED_INSTRUCTIONS, BatchClearer, Compactor, clear_old_results, scripted_summariser
from .loop import ContextRun, Transform, run_with_context


@dataclass
class Config:
    name: str
    lean: bool = True  # tool results kept small at the source
    jit: bool = False  # documents read on demand instead of pasted into the system prompt
    view: Callable[[BuildrWorld], Transform] | None = None
    compact: Callable[[BuildrWorld], Compactor] | None = None


def _compactor(instructions: str) -> Callable[[BuildrWorld], Compactor]:
    return lambda world: Compactor(get_model(scripted_summariser()), instructions, trigger_tokens=3_500, keep_recent=6, archive_dir=world.root / ".buildr")


CONFIGS = [
    Config("0 first version", lean=False),
    Config("1 lean tool results"),
    Config("2 + clear old results, every call", view=lambda world: lambda messages: clear_old_results(messages, keep=5)),
    Config("3 + clear old results, in batches", view=lambda world: BatchClearer(trigger_tokens=3_500, keep=5)),
    Config("4 + compaction, short summary", compact=_compactor(NAIVE_INSTRUCTIONS)),
    Config("5 + compaction, structured summary", compact=_compactor(STRUCTURED_INSTRUCTIONS)),
    Config("6 = 5 + documents on demand", jit=True, compact=_compactor(STRUCTURED_INSTRUCTIONS)),
]


@dataclass
class Result:
    config: Config
    out: ContextRun
    broke_rule: bool
    tests: str
    events: int = 0  # clearing batches or compactions


def run_config(config: Config) -> Result:
    with BuildrWorld(lean=config.lean) as world:
        view = config.view(world) if config.view else None
        compact = config.compact(world) if config.compact else None
        out = run_with_context(get_model(buildr_model(jit=config.jit)), world.tools(), TASK, system=world.system_prompt(preload_docs=not config.jit), view=view, compact=compact)
        if compact:
            out.extra_input_tokens, out.extra_output_tokens = compact.input_tokens, compact.output_tokens
        events = compact.compactions if compact else getattr(view, "batches", 0)
        tests = next(s.result for s in reversed(out.run.steps) if s.call.name == "run_tests").strip().splitlines()
        summary = next(line for line in tests if "passed" in line)
        return Result(config, out, world.uses_float_for_money(), summary, events)


def main() -> None:
    results = [run_config(c) for c in CONFIGS]
    base = results[0].out.total_input
    print(f"{'configuration':<38} {'largest request':>15} {'input tokens, whole run':>24} {'vs first':>9}  finance rule  tests")
    for r in results:
        print(f"{r.config.name:<38} {r.out.peak:>15,} {r.out.total_input:>24,} {r.out.total_input / base:>9.0%}  {'BROKEN' if r.broke_rule else 'kept':<12}  {r.tests}")
    for r in results[4:]:
        c = r.out
        print(f"\n{r.config.name}: {r.events} compactions, costing {c.extra_input_tokens:,} input and {c.extra_output_tokens:,} output tokens of their own")
    print("\nThe summary the agent continued from in configuration 4:")
    print(_first_summary(results[4]))
    print("\nThe summary the agent continued from in configuration 5:")
    print(_first_summary(results[5]))


def _first_summary(result: Result) -> str:
    """The first compaction summary that was sent, as the model saw it."""
    for record in result.out.calls:
        if record.blocks[2].startswith("[Summary"):
            return "\n".join("  " + line for line in record.blocks[2].splitlines())
    return "  (no compaction happened)"


if __name__ == "__main__":
    main()
