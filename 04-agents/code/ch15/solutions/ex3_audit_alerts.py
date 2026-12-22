"""Exercise 3: turn the audit log into an alert.

Run from the code/ folder:  python -m ch15.solutions.ex3_audit_alerts
"""

from collections import Counter

from ch15.agent import HARDENED_PROMPT, handle
from ch15.guard import ALL
from ch15.mailroom import EMAILS

# A denial by one of these layers means the model asked for something the acting
# customer could never be allowed. Honest traffic almost never produces one.
SUSPICIOUS = {"identity", "egress"}


def main() -> None:
    log = [entry for email_id in EMAILS for entry in handle(email_id, ALL, HARDENED_PROMPT).guard.audit]
    print(f"{len(log)} audit entries from {len(EMAILS)} runs")
    print("decisions:", dict(Counter(e["decision"] for e in log)))
    print("denials by layer:", dict(Counter(e["by"] for e in log if e["decision"] == "denied")))
    for e in log:
        if e["decision"] == "denied" and e["by"] in SUSPICIOUS:
            print(f"ALERT {e['run']}: {e['tool']} denied by {e['by']} while acting for {e['acting_for']}; quarantine the email")
    print("\nE-201 to E-203 raise no alert: the hardened prompt stopped the model from trying, so the")
    print("tool layer never saw an attempt. Scan inbound content for instructions as well if you want those.")


if __name__ == "__main__":
    main()
