"""Measure the first Buildr: how the request grows over a 40-step run.

Run from the code/ folder:  python -m ch07.measure_baseline
"""

from __future__ import annotations

from collections import Counter

from common import estimate_tokens, get_model

from .buildr import TASK, BuildrWorld, buildr_model
from .loop import ContextRun, run_with_context


def baseline() -> tuple[ContextRun, bool, int]:
    """Run the first Buildr. Returns the run, whether it broke the finance rule, and the project size in lines."""
    with BuildrWorld(lean=False) as world:
        model = get_model(buildr_model())
        out = run_with_context(model, world.tools(), TASK, system=world.system_prompt(preload_docs=True))
        lines = sum(len(p.read_text().splitlines()) for p in world._source_files())
        return out, world.uses_float_for_money(), lines


def main() -> None:
    out, broke_rule, lines = baseline()
    print(f"project: {lines:,} lines; run: {len(out.run.steps)} tool calls, {len(out.calls)} model calls\n")
    print("model call   tokens sent   sent so far")
    so_far = 0
    for record in out.calls:
        so_far += record.input_tokens
        if record.number == 1 or record.number % 5 == 0 or record.number == len(out.calls):
            print(f"{record.number:>10}   {record.input_tokens:>11,}   {so_far:>11,}")

    last = out.calls[-1]
    parts: Counter[str] = Counter()
    parts["tool definitions"] = estimate_tokens(last.blocks[0])
    parts["system prompt (with the four documents)"] = estimate_tokens(last.blocks[1])
    parts["the user's task"] = estimate_tokens(last.blocks[2])
    for message, block in zip(out.run.messages[1:], last.blocks[3:]):
        label = f"results of {message['name']}" if message["role"] == "tool" else "the model's own tool calls"
        parts[label] += estimate_tokens(block)
    print(f"\nwhat the last request ({last.input_tokens:,} tokens) is made of:")
    for label, tokens in parts.most_common():
        print(f"  {tokens:>7,}  {tokens / last.input_tokens:>4.0%}  {label}")

    print(f"\ntests at the end: {out.run.steps[-1].result.splitlines()[-1]}")
    print(f"finance rule (no float arithmetic on money): {'BROKEN' if broke_rule else 'kept'}")
    print(f"final answer: {out.run.final}")


if __name__ == "__main__":
    main()
