"""The same orchestrator without briefing rules in its prompt.

    python -m ch11.vague_brief
"""

from __future__ import annotations

from .kvartal import QUESTION
from .research import run_multi


def main() -> None:
    for label, rules in (("WITHOUT briefing rules", False), ("WITH briefing rules", True)):
        result = run_multi(QUESTION, briefing_rules=rules)
        first = result.run.steps[0]
        print(label)
        print(f"  brief sent for {first.call.args['company']}:\n    {first.call.args['brief']}")
        print(f"  filings that sub-agent read: {[s.call.args['filing_id'] for s in result.sub_runs[0].steps if s.call.name == 'read_filing']}")
        print("  summary it returned:\n    " + first.result.replace("\n", "\n    "))
        print("  final report:\n    " + result.final.replace("\n", "\n    "))
        print(f"  cost: {sum(u.calls for u in result.usages)} model calls, {sum(u.input_tokens for u in result.usages)} input tokens\n")


if __name__ == "__main__":
    main()
