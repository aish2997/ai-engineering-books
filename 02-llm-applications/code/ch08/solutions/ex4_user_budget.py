"""Exercise 4: add a per-user allowance inside the tenant's allowance, and
degrade to a short answer instead of refusing when the user is nearly out.

Run from the code/ folder:  python -m ch08.solutions.ex4_user_budget
"""

from common import user

from ch08.budgets import SYSTEM, BudgetExceeded, Ledger, scripted

FULL_OUTPUT, SHORT_OUTPUT = 400, 80


def ask(model, tenants: Ledger, users: Ledger, tenant: str, who: str, question: str) -> str:
    prompt = len(SYSTEM + question) // 4
    if prompt + SHORT_OUTPUT > min(tenants.remaining(tenant), users.remaining(who)):
        raise BudgetExceeded(f"{who} has {users.remaining(who):,} tokens left today")
    cap = FULL_OUTPUT if prompt + FULL_OUTPUT <= users.remaining(who) else SHORT_OUTPUT
    reply = model.chat([user(question)], system=SYSTEM, max_tokens=cap)
    spent = reply.input_tokens + reply.output_tokens
    tenants.record(tenant, spent)
    users.record(who, spent)
    return f"answered with an output cap of {cap}"


def main() -> None:
    model, tenants, users = scripted(), Ledger(daily_limit=2_000_000), Ledger(daily_limit=89_400)
    for i in range(1, 5):
        try:
            print(f"request {i} from ana: {ask(model, tenants, users, 'northwind', 'ana', 'What was total revenue?')}; "
                  f"{users.remaining('ana'):,} left")
        except BudgetExceeded as exc:
            print(f"request {i} from ana: refused ({exc})")
    print(f"request 1 from ben: {ask(model, tenants, users, 'northwind', 'ben', 'What was total revenue?')}")
    print(f"tenant northwind has used {tenants.used['northwind']:,} of {tenants.daily_limit:,}")


if __name__ == "__main__":
    main()
