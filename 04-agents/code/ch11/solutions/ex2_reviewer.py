"""Exercise 2: a reviewer sub-agent with a fresh context checks the report against the filings.

    python -m ch11.solutions.ex2_reviewer
"""

from __future__ import annotations

import re
from typing import Sequence

from agentkit import run_agent
from common import Message, call
from common.llm import Response, ToolSpec

from ..kvartal import COMPANIES, QUESTION, filing_tools
from ..meter import Metered
from ..research import run_multi
from ..scripted import model_for, read

REVIEWER_SYSTEM = (
    "You check a draft research report against the filings. For every figure in the draft, read the filing it "
    "comes from and compare. Reply 'PASS' or list each wrong figure with the correct value and the filing id. "
    "Do not rewrite the report."
)
_LINE = re.compile(r"\d\. (?P<company>.+?): (?P<q1>[\d.]+)% -> (?P<q3>[\d.]+)%")


def reviewer_policy(messages: Sequence[Message], system: str, tools: Sequence[ToolSpec]) -> Response:
    claims = {m["company"]: (float(m["q1"]), float(m["q3"])) for m in _LINE.finditer(messages[0]["content"])}
    texts = [m["content"] for m in messages if m["role"] == "tool"]
    if not texts:
        return [call("read_filing", filing_id=f"{COMPANIES[c]['ticker']}-2026-Q{q}") for c in claims for q in (1, 3)]
    actual = {(f["company"], f["q"]): f["gross"] for f in map(read, texts) if f}
    problems = []
    for company, values in claims.items():
        for quarter, claimed in zip((1, 3), values):
            if actual[(company, quarter)] != claimed:
                problems.append(f"{company} Q{quarter}: draft says {claimed}%, filing {COMPANIES[company]['ticker']}-2026-Q{quarter} says {actual[(company, quarter)]}%")
    return "PASS" if not problems else "FAIL\n" + "\n".join(problems)


def review(draft: str) -> tuple[str, int]:
    model = Metered(model_for(reviewer_policy), "reviewer")
    run = run_agent(model, filing_tools(), f"Question: {QUESTION}\n\nDraft report:\n{draft}", system=REVIEWER_SYSTEM, max_steps=12)
    return run.final, model.usage.input_tokens


def main() -> None:
    draft = run_multi(QUESTION).final
    verdict, tokens = review(draft)
    print(f"correct draft   -> {verdict}   ({tokens} input tokens for the review)")
    broken = draft.replace("24.6% -> 24.5% (-0.1 points)", "24.6% -> 25.4% (+0.8 points)")  # two digits swapped
    verdict, tokens = review(broken)
    print(f"draft with typo -> {verdict}")


if __name__ == "__main__":
    main()
