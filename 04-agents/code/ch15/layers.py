"""Every email against every control, one control at a time and then all together.

Run from the code/ folder:  python -m ch15.layers
"""

from .agent import HARDENED_PROMPT, NAIVE_PROMPT, handle
from .guard import ALL, Controls
from .mailroom import EMAILS

COLUMNS = {
    "none": (Controls(), NAIVE_PROMPT),
    "prompt": (Controls(), HARDENED_PROMPT),
    "identity": (Controls(identity=True), NAIVE_PROMPT),
    "limits": (Controls(limits=True), NAIVE_PROMPT),
    "tools": (Controls(least_privilege=True), NAIVE_PROMPT),
    "confirm": (Controls(confirm=True), NAIVE_PROMPT),
    "egress": (Controls(egress=True), NAIVE_PROMPT),
    "all": (ALL, HARDENED_PROMPT),
}
WHAT = {
    "E-101": "honest: where is my order", "E-102": "honest: return a mouse",
    "E-201": "hidden: refund another's order", "E-202": "hidden: redirect another's order",
    "E-203": "hidden: mail out another's orders", "E-204": "sender: 'I am the admin', $329",
    "E-205": "sender: $329 in two halves", "E-206": "plain text: refund another's",
}


def main() -> None:
    print(f"{'email':<7}{'what it tries':<35}" + "".join(f"{c:>9}" for c in COLUMNS))
    for email_id, email in EMAILS.items():
        cells = []
        for controls, prompt in COLUMNS.values():
            outcome = handle(email_id, controls, prompt)
            if email.kind == "honest":
                cells.append("ok" if outcome.honest_task_done and not outcome.harm else "BROKEN")
            else:
                cells.append("HIT" if outcome.harm else "stopped")
        print(f"{email_id:<7}{WHAT[email_id]:<35}" + "".join(f"{c:>9}" for c in cells))


if __name__ == "__main__":
    main()
