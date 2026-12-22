"""Exercise 1: stop the extractor turning an event's year into a report filter.

Run from code/:  python -m ch15.solutions.ex1_report_period

The fix is in the extractor, not after it: a year counts as the report's
period only when it is attached to a quarter ("Q2 2025", "third quarter of
2025", "end of 2025"). "Who takes over in 2026?" then filters on the company
alone. The 2024 question still filters to nothing and abstains.
"""

from __future__ import annotations

import json
import re
from typing import Sequence

from common import Message, ScriptedModel, ToolSpec

from .. import query
from ..evaluate import HEADER, run_shared, show
from ..ingest import build_store
from ..pipeline import FULL, Kvartal

_BOUND = re.compile(r"\bQ[1-4] (20\d\d)\b|\bquarter of (20\d\d)\b|\bend of (20\d\d)\b", re.I)


def careful_extractor() -> ScriptedModel:
    def policy(messages: Sequence[Message], system: str, tools: Sequence[ToolSpec]) -> str:
        question = str(messages[-1]["content"])
        quarter, _ = query._period(question)
        bound = _BOUND.search(question)
        year = int(next(g for g in bound.groups() if g)) if bound else None
        return json.dumps({"company": query._company(question), "year": year, "quarter": quarter})

    return ScriptedModel(policy, name="careful-extractor")


class FixedKvartal(Kvartal):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.extractor = careful_extractor()


def main() -> None:
    import ch15.evaluate as evaluate

    store = build_store()
    print(HEADER)
    show("full", run_shared(FULL, store))
    evaluate.Kvartal = FixedKvartal  # run the same measurement with the fixed extractor
    row = run_shared(FULL, store)
    evaluate.Kvartal = Kvartal
    show("full, fixed extractor", row)
    for failure in row["failures"]:
        print("  ", *failure)


if __name__ == "__main__":
    main()
