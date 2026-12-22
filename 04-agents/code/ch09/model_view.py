"""What the model was actually sent by each version: system prompt, one tool schema, one error.

Run from the code/ folder:  python -m ch09.model_view
"""

from __future__ import annotations

import json
import logging

from ch09 import helpline_case as case
from ch09 import own_loop, with_adk, with_agent_framework, with_langgraph, with_pydantic_ai
from worlds.helpline import HelplineWorld

if __name__ == "__main__":
    logging.disable(logging.CRITICAL)
    for module in (own_loop, with_langgraph, with_pydantic_ai, with_adk, with_agent_framework):
        case.REQUESTS.clear()
        module.run(case.SCENARIOS[2][1], HelplineWorld())  # the scenario with the bad order id
        first, second = case.REQUESTS[0], case.REQUESTS[1]
        added = first["system"].replace(case.SYSTEM_PROMPT, "").strip()
        schema = next(t["input_schema"] for t in first["tools"] if t["name"] == "lookup_order")
        print(f"--- {module.__name__.split('.')[-1]}")
        print(f"  system prompt: {'unchanged' if not added else 'ours plus ' + repr(added)}")
        print(f"  lookup_order schema: {json.dumps(schema, sort_keys=True)}")
        print(f"  after the bad id, the adapter saw: {second['messages'][-1]['content']!r}")
