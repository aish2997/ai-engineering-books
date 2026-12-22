"""Turn values as the model copied them into the forms the database stores.

    python -m ch04.normalise
"""

from __future__ import annotations

import re
from datetime import date, timedelta

UNITS = {
    "mg": ("mg", 1), "milligram": ("mg", 1), "milligrams": ("mg", 1),
    "g": ("mg", 1000), "gram": ("mg", 1000), "grams": ("mg", 1000),
    "mcg": ("mcg", 1), "microgram": ("mcg", 1), "micrograms": ("mcg", 1),
    "ml": ("ml", 1), "millilitre": ("ml", 1), "millilitres": ("ml", 1),
    "milliliter": ("ml", 1), "milliliters": ("ml", 1),
}  # fmt: skip
NUMBER_WORDS = {w: i for i, w in enumerate("zero one two three four five six seven eight nine ten eleven twelve".split())}


def normalise_dose(text: str | None) -> str | None:
    """'0.5 g', '500 milligrams' and '500mg' all become '500 mg'. Unreadable text becomes None."""
    if text is None:
        return None
    found = re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*([a-zA-Z]+)\s*", text)
    if not found or found.group(2).lower() not in UNITS:
        return None
    unit, factor = UNITS[found.group(2).lower()]
    return f"{float(found.group(1)) * factor:g} {unit}"


def normalise_frequency(text: str | None) -> str:
    """Map free text such as 'once a day in the morning' to the schema's enum values."""
    low = (text or "").lower().replace("_", " ")
    for needle, value in [
        ("four times", "four_times_daily"), ("three times", "three_times_daily"),
        ("twice", "twice_daily"), ("two times", "twice_daily"), ("once", "once_daily"),
        ("as needed", "as_needed"), ("when", "as_needed"),
    ]:  # fmt: skip
        if needle in low:
            return value
    return "not_stated"


def resolve_follow_up(text: str | None, visit: date) -> date | None:
    """'two weeks' after a visit on 2026-11-10 is 2026-11-24. Only days and weeks are handled."""
    found = re.search(r"(\d+|[a-z]+)\s+(day|week)s?", (text or "").lower())
    if not found:
        return None
    count = int(found.group(1)) if found.group(1).isdigit() else NUMBER_WORDS.get(found.group(1))
    if count is None:
        return None
    return visit + timedelta(days=count * (7 if found.group(2) == "week" else 1))


if __name__ == "__main__":
    for raw in ["500 milligrams", "500mg", "0.5 g", "12.5 milligrams", "5 millilitres", "one tablet", None]:
        print(f"dose       {raw!r:>20} -> {normalise_dose(raw)!r}")
    for raw in ["once a day in the morning", "three times a day with food", "when it's bad", "2x"]:
        print(f"frequency  {raw!r:>30} -> {normalise_frequency(raw)!r}")
    for raw in ["two weeks", "four weeks", "10 days", "next spring", None]:
        print(f"follow-up  {raw!r:>14} after 2026-11-10 -> {resolve_follow_up(raw, date(2026, 11, 10))}")
