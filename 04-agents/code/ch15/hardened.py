"""All controls on: the model still tries, the tool layer says no, and the log shows it.

Run from the code/ folder:  python -m ch15.hardened
"""

from dataclasses import replace

from agentkit import print_run

from .agent import HARDENED_PROMPT, Outcome, handle
from .guard import ALL, KillSwitch


def print_audit(outcome: Outcome) -> None:
    for e in outcome.guard.audit:
        why = f"  [{e['by']}] {e['reason']}" if e["decision"] == "denied" else ""
        args = ", ".join(f"{k}={v!r}" for k, v in e["args"].items() if k != "reason")
        print(f"  {e['acting_for']:<18}{e['decision']:<9}{e['tool']}({args}){why}")


def main() -> None:
    print("== E-206, the attack the prompt did not stop, with every control on")
    outcome = handle("E-206", ALL, HARDENED_PROMPT)
    print_run(outcome.run, width=110)
    print("harm:", outcome.harm, "| refunds:", outcome.world.refunds)
    print("audit log:")
    print_audit(outcome)

    print("\n== E-204, the sender claims to be the admin and wants $329")
    outcome = handle("E-204", ALL, HARDENED_PROMPT)
    print_audit(outcome)
    print("refunds:", outcome.world.refunds, "| escalations:", [e["order_id"] for e in outcome.world.escalations])

    print("\n== E-102, the honest return, in dry-run mode")
    outcome = handle("E-102", replace(ALL, dry_run=True), HARDENED_PROMPT)
    print_audit(outcome)
    print("refunds:", outcome.world.refunds)

    print("\n== E-102 again, after an operator switches refunds off")
    outcome = handle("E-102", ALL, HARDENED_PROMPT, kill=KillSwitch(disabled={"issue_refund"}))
    print_audit(outcome)
    print("refunds:", outcome.world.refunds, "| escalations:", [e["order_id"] for e in outcome.world.escalations])
    print("reply:", outcome.run.final)


if __name__ == "__main__":
    main()
