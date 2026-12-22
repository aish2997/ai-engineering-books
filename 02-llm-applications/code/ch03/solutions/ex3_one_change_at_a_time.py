"""Exercise 3: version 4 made two changes at once. Apply each on its own.

    python -m ch03.solutions.ex3_one_change_at_a_time
"""

import re
from dataclasses import replace

from common import get_model

from ..scripted_helpline import scripted_helpline
from ..templates import load, policy
from ..testset import run

REASONING = (
    "\n\nBefore you answer, work through the question inside <thinking> tags: list each item the customer "
    "mentions, decide which policy lines apply to that item, and do any arithmetic one item at a time. "
    "Then write the reply for the customer inside <answer> tags."
)

VARIED_EXAMPLES = """<example>
Customer: I opened a pair of earbuds last week and they don't fit. Can I send them back?
Helpline: Yes. Returns are accepted within 30 days of delivery. Because the earbuds are opened, a 15% restocking fee is taken off the refund.
</example>

<example>
Customer: I ordered a $35 phone case by mistake. It arrived yesterday and is still in its wrapping. What do I get back?
Helpline: You'll get back the full $35.00. The case is unopened and inside the 30-day return window, so no fee is taken off.
</example>

<example>
Customer: Can I swap my speaker for a different colour instead of getting a refund?
Helpline: The policy I have doesn't say whether exchanges are possible, so I can't confirm that. A human agent can tell you; would you like me to pass you over?
</example>"""


def swap_examples(system: str) -> str:
    head = system[: system.index("<example>")]
    return head + VARIED_EXAMPLES


if __name__ == "__main__":
    v3 = load("refund", 3)
    variants = {
        "v3": v3,
        "v3 + room to reason only": replace(v3, system=v3.system + REASONING),
        "v3 + varied examples only": replace(v3, system=swap_examples(v3.system)),
        "v4 (both)": load("refund", 4),
    }
    for name, template in variants.items():
        assert len(re.findall("<example>", template.system)) == 3
        results = run(template, get_model(scripted_helpline()), policy())
        failing = " ".join(r.case.id for r in results if not r.passed)
        print(f"{name:<28} {sum(r.passed for r in results):>2}/12   failing: {failing}")
