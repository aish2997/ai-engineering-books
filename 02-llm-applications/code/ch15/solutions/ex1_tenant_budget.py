"""Exercise 1: a daily spending limit per tenant, enforced before the model is called.

Run from code/:  python -m ch15.solutions.ex1_tenant_budget
"""

from __future__ import annotations

from collections import defaultdict
from typing import Annotated

from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.testclient import TestClient

from ch15.app import Question
from ch15.lexa import Lexa, build
from ch15.qa import Answer

DAILY_BUDGET_USD = 0.01  # tiny, so the demo reaches it in a few questions
SECONDS_PER_DAY = 86_400

app = FastAPI()
lexa, _, _ = build()
spent: dict[tuple[str, int], float] = defaultdict(float)  # (tenant, day number) -> dollars


def get_lexa() -> Lexa:
    return lexa


@app.post("/contracts/{contract_id}/ask")
def ask(contract_id: str, body: Question, lexa: Annotated[Lexa, Depends(get_lexa)],
        x_tenant: Annotated[str, Header()]) -> Answer:
    key = (x_tenant, int(lexa.clock.now() // SECONDS_PER_DAY))
    if spent[key] >= DAILY_BUDGET_USD:
        # Checked before the call: a request already in flight may take the tenant slightly over.
        raise HTTPException(status_code=429, detail="Daily budget reached", headers={"Retry-After": "3600"})
    before = lexa.ledger.usd
    answer = lexa.ask(contract_id, body.question)
    spent[key] += lexa.ledger.usd - before
    return answer


if __name__ == "__main__":
    client = TestClient(app)
    questions = ["How long is the initial term?", "Can the price go up?", "Which law governs the agreement?",
                 "What interest applies to overdue amounts?", "How long is the initial term?"]
    for tenant in ("firm-a", "firm-b"):
        for question in questions if tenant == "firm-a" else questions[:1]:
            r = client.post("/contracts/msa-harbourline/ask", json={"question": question}, headers={"X-Tenant": tenant})
            print(f"{tenant}  {r.status_code}  spent today ${spent[(tenant, 0)]:.4f}  {question}")
    lexa.clock.sleep(SECONDS_PER_DAY)
    r = client.post("/contracts/msa-harbourline/ask", json={"question": questions[0]}, headers={"X-Tenant": "firm-a"})
    print(f"firm-a  {r.status_code}  the next day")
