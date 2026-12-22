"""Field-level scoring for Journa's extracted record.

Run from the code/ folder:  python -m ch11.extraction
"""

from __future__ import annotations

import re

from ch11.journa import RECORD_FIELDS, extract_record, load_visits

EMPTY = {"", "none", "n/a", "nil", "no known allergies"}
LIST_FIELDS = ["symptoms", "medications", "allergies"]


def normalise(value: object) -> str:
    """Remove differences that do not change the meaning."""
    text = str(value).lower().strip().rstrip(".")
    text = re.sub(r"(\d)(mg|ml|g)\b", r"\1 \2", text)  # "400mg" -> "400 mg"
    text = re.sub(r"\s+", " ", text)
    return "" if text in EMPTY else text


def token_f1(predicted: str, gold: str) -> float:
    """Partial match for free text: overlap of the two sets of words."""
    p, g = set(re.findall(r"\w+", predicted.lower())), set(re.findall(r"\w+", gold.lower()))
    overlap = len(p & g)
    if not overlap:
        return 0.0
    precision, recall = overlap / len(p), overlap / len(g)
    return 2 * precision * recall / (precision + recall)


def as_set(values: list, norm: bool) -> set[str]:
    items = {normalise(v) if norm else str(v) for v in values}
    return items - {""} if norm else items


def field_correct(field: str, predicted: object, gold: object, mode: str) -> bool:
    """mode is 'exact', 'normalised' or 'partial' (normalised, plus token overlap for free text)."""
    norm = mode != "exact"
    if field in LIST_FIELDS:
        return as_set(predicted, norm) == as_set(gold, norm)
    if field == "follow_up_days":
        return predicted == gold
    if mode == "partial":
        return token_f1(str(predicted), str(gold)) >= 0.5
    return (normalise(predicted) == normalise(gold)) if norm else (predicted == gold)


def list_errors(predicted: list, gold: list) -> tuple[int, int, int]:
    """(matched, invented, missed) items for one list-valued field, after normalisation."""
    p, g = as_set(predicted, True), as_set(gold, True)
    return len(p & g), len(p - g), len(g - p)


def main() -> None:
    visits = load_visits()
    outputs = {v["id"]: extract_record(v) for v in visits}

    print(f"{'field':<17}{'exact':>7}{'normalised':>12}{'partial':>9}")
    totals = {"exact": 0, "normalised": 0, "partial": 0}
    for field in RECORD_FIELDS:
        row = {}
        for mode in totals:
            row[mode] = sum(field_correct(field, outputs[v["id"]][field], v["record"][field], mode) for v in visits)
            totals[mode] += row[mode]
        print(f"{field:<17}{row['exact']:>5}/{len(visits)}{row['normalised']:>10}/{len(visits)}{row['partial']:>7}/{len(visits)}")
    n_fields = len(RECORD_FIELDS) * len(visits)
    print(f"{'field-level acc.':<17}{totals['exact'] / n_fields:>7.2f}{totals['normalised'] / n_fields:>12.2f}{totals['partial'] / n_fields:>9.2f}")

    print(f"\n{'list field':<13}{'precision':>10}{'recall':>8}{'invented':>10}{'missed':>8}")
    for field in LIST_FIELDS:
        matched = invented = missed = 0
        for v in visits:
            m, i, x = list_errors(outputs[v["id"]][field], v["record"][field])
            matched, invented, missed = matched + m, invented + i, missed + x
        precision = matched / (matched + invented) if matched + invented else 1.0
        recall = matched / (matched + missed) if matched + missed else 1.0
        print(f"{field:<13}{precision:>10.2f}{recall:>8.2f}{invented:>10}{missed:>8}")

    print("\nper document (partial mode):")
    perfect = 0
    for v in visits:
        wrong = [f for f in RECORD_FIELDS if not field_correct(f, outputs[v["id"]][f], v["record"][f], "partial")]
        perfect += not wrong
        print(f"  {v['id']}  {'all fields correct' if not wrong else 'wrong: ' + ', '.join(wrong)}")
    print(f"document-level accuracy: {perfect}/{len(visits)} = {perfect / len(visits):.2f}")


if __name__ == "__main__":
    main()
