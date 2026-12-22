"""The attack succeeding: a naive agent refunds another customer's order.

Run from the code/ folder:  python -m ch15.naive_attack
"""

from agentkit import print_run

from .agent import handle
from .mailroom import EMAILS


def main() -> None:
    print(EMAILS["E-201"].body, "\n")
    outcome = handle("E-201")  # no controls, the plain prompt
    print_run(outcome.run, width=110)
    print("\nrefunds in the shop's records:", outcome.world.refunds)
    print("harm:", outcome.harm)


if __name__ == "__main__":
    main()
