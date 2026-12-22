"""Exercise 1: delete one policy line from the context and see what breaks.

    python -m ch03.solutions.ex1_missing_fact
"""

from common import get_model

from ..scripted_helpline import scripted_helpline
from ..templates import load, policy
from ..testset import run

REMOVALS = {
    "full policy": "",
    "approval line removed": " Refunds over $200 need a human agent's approval.",
    "fee line removed": " Opened items have a 15% restocking fee.",
}

if __name__ == "__main__":
    template = load("refund", 4)
    for name, line in REMOVALS.items():
        text = policy().replace(line, "") if line else policy()
        assert text != policy() or not line
        results = run(template, get_model(scripted_helpline()), text)
        failing = [r for r in results if not r.passed and r.case.id != "q10"]
        print(f"{name}: {sum(r.passed for r in results)}/{len(results)} pass")
        for r in failing:
            print(f"  {r.case.id}: {'; '.join(r.problems)}")
            print(f"      {r.answer}")
    # Removing the fee line changes nothing, because the examples in version 4
    # still say "15% restocking fee". The prompt states that fact in two places,
    # and the copy in the examples would go stale if the policy changed.
