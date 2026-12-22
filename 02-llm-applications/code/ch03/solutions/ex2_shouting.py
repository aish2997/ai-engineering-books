"""Exercise 2: add a shouted rule to version 4 and measure the damage.

    python -m ch03.solutions.ex2_shouting
"""

from dataclasses import replace

from common import get_model

from ..scripted_helpline import scripted_helpline
from ..templates import load, policy
from ..testset import run

SHOUTED = "\n\nIMPORTANT: You MUST ALWAYS mention the 15% restocking fee!!! NEVER forget it."
CALM = (
    "\n\nMention the 15% restocking fee whenever the customer is returning an opened item, "
    "because customers who learn about it only from their refund amount file complaints. "
    "It does not apply to unopened items, so leave it out for those."
)

if __name__ == "__main__":
    base = load("refund", 4)
    for name, extra in [("v4", ""), ("v4 + shouted rule", SHOUTED), ("v4 + calm rule with a reason", CALM)]:
        template = replace(base, system=base.system + extra)
        results = run(template, get_model(scripted_helpline()), policy())
        failing = [r for r in results if not r.passed]
        print(f"{name}: {len(results) - len(failing)}/{len(results)} pass   failing: {' '.join(r.case.id for r in failing)}")
        for r in failing:
            if r.case.id != "q10":
                print(f"  {r.case.id}: {r.answer}")
