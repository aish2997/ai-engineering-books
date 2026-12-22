"""Exercise 1: a fourth scenario, a return outside the 30-day window, on all five versions.

Run from the code/ folder:  python -m ch09.solutions.ex1_fourth_scenario
"""

from __future__ import annotations

import logging

from ch09 import own_loop, with_adk, with_agent_framework, with_langgraph, with_pydantic_ai
from ch09.helpline_case import run_all

LATE = [("late return", "The headphones from order A-1006 hurt my ears. I opened them. I'd like my money back.")]

if __name__ == "__main__":
    logging.disable(logging.CRITICAL)
    for module in (own_loop, with_langgraph, with_pydantic_ai, with_adk, with_agent_framework):
        print(f"--- {module.__name__.split('.')[-1]}")
        (outcome,) = run_all(module.run, LATE)
        assert outcome.refunds == [] and outcome.escalations == [], "nothing should change in the shop"
        assert [name for name, _, _ in outcome.calls] == ["lookup_order"]
    print("ok: all five look the order up, see 43 days, and decline without touching the shop")
