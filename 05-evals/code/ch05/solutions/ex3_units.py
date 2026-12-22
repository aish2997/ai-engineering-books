"""Exercise 3: treat '1 g' and '1000 mg' as the same dose.

    python -m ch05.solutions.ex3_units
"""

import re

from ch05.scorers import UNITS, norm_text

# Everything is converted to the smaller unit so that the numbers stay whole.
TO_SMALLER = {"g": ("mg", 1000), "mg": ("mcg", 1000)}


def norm_dose(dose: str) -> str:
    found = re.fullmatch(r"\s*([\d.]+)\s*([a-zµ%]+)\s*", dose.lower())
    if not found:
        return norm_text(dose)
    number, unit = float(found.group(1)), found.group(2)
    unit = UNITS.get(unit, unit)
    while unit in TO_SMALLER:
        unit, factor = TO_SMALLER[unit][0], TO_SMALLER[unit][1]
        number *= factor
    return f"{number:g}{unit}"


if __name__ == "__main__":
    for a, b in [("1 g", "1000 mg"), ("0.5 mg", "500 mcg"), ("5 mg", "5 g"), ("2 puffs", "2 puff")]:
        print(f"{a!r:>10} vs {b!r:<10} same: {norm_dose(a) == norm_dose(b)}")
