"""Exercise 4: fail the build when a model id is not pinned.

Run from code/: python -m ch09.solutions.ex4_pinned_ids
"""

import re
from datetime import date

# One place that names every model the application uses. The ids are made up.
MODELS = {
    "intent_small": {"id": "acme-small-2026-08-01", "retires": date(2027, 8, 1)},
    "intent_large": {"id": "acme-large-3.1", "retires": date(2027, 3, 15)},
    "summaries": {"id": "acme-medium-latest", "retires": None},
}

FLOATING = re.compile(r"(latest|preview|default)$")
HAS_VERSION = re.compile(r"\d")


def problems(models: dict, today: date, warn_days: int = 90) -> list[str]:
    found = []
    for use, entry in models.items():
        model_id, retires = entry["id"], entry["retires"]
        if FLOATING.search(model_id) or not HAS_VERSION.search(model_id):
            found.append(f"{use}: '{model_id}' is an alias that can change under you; pin a version")
        if retires and (retires - today).days <= warn_days:
            found.append(f"{use}: '{model_id}' retires on {retires}, in {(retires - today).days} days; plan the migration")
    return found


def main() -> None:
    for today in (date(2026, 12, 1), date(2027, 1, 10)):
        print(f"checked on {today}:")
        for line in problems(MODELS, today) or ["no problems"]:
            print("  " + line)


if __name__ == "__main__":
    main()
