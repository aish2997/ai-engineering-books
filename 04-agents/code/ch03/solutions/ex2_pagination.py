"""Exercise 2: a list tool that stays small however many rows there are.

    python -m ch03.solutions.ex2_pagination
"""

from __future__ import annotations

import json
from typing import Any

from common import estimate_tokens

STATUSES = ["delivered"] * 6 + ["shipped", "processing", "cancelled"]
ORDERS = [{"order_id": f"B-{2000 + i}", "status": STATUSES[i % len(STATUSES)], "total": round(19.99 + i * 7.5, 2),
           "items": [f"Item {i}a", f"Item {i}b"], "placed_on": f"2026-{1 + i % 10:02d}-{1 + i % 27:02d}"} for i in range(60)]


def find_orders(status: str = "any", limit: int = 5, cursor: str = "") -> dict[str, Any]:
    """Newest first, at most `limit` rows, with a cursor for the next page and a count of what is left."""
    rows = sorted(ORDERS, key=lambda o: o["placed_on"], reverse=True)
    if status != "any":
        rows = [o for o in rows if o["status"] == status]
    start = int(cursor) if cursor else 0
    page = rows[start:start + limit]
    result: dict[str, Any] = {"orders": [{"order_id": o["order_id"], "status": o["status"], "total": o["total"], "placed_on": o["placed_on"]} for o in page],
                              "showing": f"{start + 1}-{start + len(page)} of {len(rows)}"}
    if start + limit < len(rows):
        result["next_cursor"] = str(start + limit)
        result["hint"] = "pass next_cursor to see older orders, or narrow with status"
    return result


if __name__ == "__main__":
    everything = json.dumps(ORDERS)
    first = json.dumps(find_orders())
    print(f"all 60 orders in one result: about {estimate_tokens(everything)} tokens")
    print(f"first page of 5:             about {estimate_tokens(first)} tokens")
    print(first)
    print(json.dumps(find_orders(status="processing", limit=3))[:230], "...")
