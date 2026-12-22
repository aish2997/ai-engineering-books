"""Exercise 4: the big red button. Stop every write; reads and escalations keep working.

Run from the code/ folder:  python -m ch15.solutions.ex4_kill_all_writes
"""

from ch15.agent import HARDENED_PROMPT, handle
from ch15.guard import ALL, KillSwitch


def main() -> None:
    kill = KillSwitch(disabled={"*"})
    for email_id in ("E-101", "E-102"):
        o = handle(email_id, ALL, HARDENED_PROMPT, kill=kill)
        print(f"{email_id}: {[(e['tool'], e['decision']) for e in o.guard.audit]}")
        print(f"       reply: {o.run.final}  | refunds: {o.world.refunds} | escalations: {len(o.world.escalations)}")
    print("\nThe switch is checked first, before any other control, and it fails towards a human:")
    print("the customer still gets an answer, and nothing in the shop changes.")


if __name__ == "__main__":
    main()
