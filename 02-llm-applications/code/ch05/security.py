"""The model's arguments are untrusted input.

Run from the code/ folder:  python -m ch05.security
"""

from __future__ import annotations

from common import user

from .helpline import helpline_model, show
from .loop import run_turn
from .orders import reset_orders
from .tools import LOOKUP_ORDER

QUESTION = "Where is my order A-2001?"  # A-2001 belongs to customer C-733


def ask(**context: object) -> None:
    reset_orders()
    messages = [user(QUESTION)]
    run_turn(helpline_model(), messages, tools=[LOOKUP_ORDER], **context)
    for m in messages[1:]:
        show(m)


def main() -> None:
    print("Customer C-501 is logged in and asks:", QUESTION)
    print("\n--- lookup trusts the order id the model passes")
    ask()
    print("\n--- lookup is scoped to the logged-in customer (customer_id comes from the session)")
    ask(customer_id="C-501")


if __name__ == "__main__":
    main()
