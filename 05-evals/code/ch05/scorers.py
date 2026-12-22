"""Code-based scorers for Journa's structured records."""

from __future__ import annotations

import json
import re
from typing import Any

from evalkit import Case, Score

# ---- schema validation -----------------------------------------------------

STRING_LIST = {"type": "array", "items": {"type": "string"}}

# A small subset of JSON Schema: type, required, properties, items.
RECORD_SCHEMA = {
    "type": "object",
    "required": ["symptoms", "medications", "allergies", "plan"],
    "properties": {
        "symptoms": STRING_LIST,
        "medications": {
            "type": "array",
            "items": {
                "type": "object",
                "required": ["name", "dose", "frequency"],
                "properties": {"name": {"type": "string"}, "dose": {"type": "string"}, "frequency": {"type": "string"}},
            },
        },
        "allergies": STRING_LIST,
        "plan": STRING_LIST,
    },
}

PYTHON_TYPES = {"object": dict, "array": list, "string": str, "number": (int, float), "boolean": bool}


def validate(value: Any, schema: dict, path: str = "$") -> list[str]:
    """Return a list of problems; an empty list means the value fits the schema."""
    if not isinstance(value, PYTHON_TYPES[schema["type"]]):
        return [f"{path}: expected {schema['type']}, got {type(value).__name__}"]
    problems: list[str] = []
    if schema["type"] == "object":
        for key in schema.get("required", []):
            if key not in value:
                problems.append(f"{path}: missing required field '{key}'")
        for key, sub in schema.get("properties", {}).items():
            if key in value:
                problems += validate(value[key], sub, f"{path}.{key}")
    if schema["type"] == "array" and "items" in schema:
        for i, item in enumerate(value):
            problems += validate(item, schema["items"], f"{path}[{i}]")
    return problems


def parse_json(output: str) -> Any | None:
    try:
        return json.loads(output)
    except (json.JSONDecodeError, TypeError):
        return None


def parse_record(output: str) -> dict | None:
    """The record if the output is JSON that fits the schema, otherwise None."""
    record = parse_json(output)
    return record if record is not None and not validate(record, RECORD_SCHEMA) else None


def valid_json(case: Case, output: str) -> Score:
    return Score("valid_json", float(parse_json(output) is not None))


def schema_valid(case: Case, output: str) -> Score:
    record = parse_json(output)
    if record is None:
        return Score("schema_valid", 0.0, "not JSON")
    problems = validate(record, RECORD_SCHEMA)
    return Score("schema_valid", float(not problems), "; ".join(problems))


# ---- normalisation ---------------------------------------------------------

UNITS = {"milligrams": "mg", "milligram": "mg", "micrograms": "mcg", "microgram": "mcg", "ug": "mcg", "µg": "mcg", "puff": "puffs"}
FREQUENCIES = {
    "daily": "once daily", "once a day": "once daily", "qd": "once daily", "od": "once daily", "every day": "once daily",
    "bid": "twice daily", "bd": "twice daily", "twice a day": "twice daily", "2x daily": "twice daily",
    "tid": "three times daily", "tds": "three times daily", "three times a day": "three times daily",
    "prn": "as needed", "when required": "as needed", "when needed": "as needed",
    "nightly": "at night", "at bedtime": "at night", "qhs": "at night", "nocte": "at night",
}


def norm_text(text: str) -> str:
    return " ".join(text.lower().split()).strip(" .")


def norm_dose(dose: str) -> str:
    """'5 mg', '5mg', '5.0 MG' and '5 milligrams' all become '5mg'."""
    found = re.fullmatch(r"\s*([\d.]+)\s*([a-zµ%]+)\s*", dose.lower())
    if not found:
        return norm_text(dose)
    number, unit = float(found.group(1)), found.group(2)
    return f"{number:g}{UNITS.get(unit, unit)}"


def norm_frequency(frequency: str) -> str:
    text = norm_text(frequency)
    return FREQUENCIES.get(text, text)


Med = tuple[str, str, str]


def med_key(med: dict, normalise: bool = True) -> Med:
    if not normalise:
        return (med["name"], med["dose"], med["frequency"])
    return (norm_text(med["name"]), norm_dose(med["dose"]), norm_frequency(med["frequency"]))


# ---- precision, recall, F1 -------------------------------------------------


def prf(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    """Precision, recall and F1 from counts. Empty-versus-empty counts as perfect."""
    precision = tp / (tp + fp) if tp + fp else 1.0
    recall = tp / (tp + fn) if tp + fn else 1.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return precision, recall, f1


def medication_counts(expected: dict, record: dict | None, normalise: bool = True) -> tuple[int, int, int]:
    """(true positives, false positives, false negatives) for one case."""
    want = {med_key(m, normalise) for m in expected["medications"]}
    if record is None:  # an unusable record finds nothing
        return 0, 0, len(want)
    got = {med_key(m, normalise) for m in record["medications"]}
    return len(want & got), len(got - want), len(want - got)


def _med_score(name: str, index: int, case: Case, output: str) -> Score:
    tp, fp, fn = medication_counts(case.expected, parse_record(output))
    return Score(name, prf(tp, fp, fn)[index], f"tp={tp} fp={fp} fn={fn}")


def med_precision(case: Case, output: str) -> Score:
    return _med_score("med_precision", 0, case, output)


def med_recall(case: Case, output: str) -> Score:
    return _med_score("med_recall", 1, case, output)


def med_f1(case: Case, output: str) -> Score:
    return _med_score("med_f1", 2, case, output)


# ---- must not invent -------------------------------------------------------


def invented_medications(transcript: str, record: dict) -> list[str]:
    """Medicine names in the record that never appear in the transcript."""
    text = transcript.lower()
    return [m["name"] for m in record["medications"] if norm_text(m["name"]) not in text]


def no_invented_meds(case: Case, output: str) -> Score:
    record = parse_record(output)
    if record is None:
        return Score("no_invented_meds", 0.0, "no usable record")
    invented = invented_medications(case.input, record)
    return Score("no_invented_meds", float(not invented), f"not in transcript: {invented}" if invented else "")


# ---- field-level accuracy --------------------------------------------------


def field_matches(field: str, expected: dict, record: dict) -> bool:
    if field == "medications":
        return {med_key(m) for m in expected[field]} == {med_key(m) for m in record[field]}
    return {norm_text(x) for x in expected[field]} == {norm_text(x) for x in record[field]}


def field_scorer(field: str):
    """Build a scorer: 1.0 if this field equals the reference as a set, after normalisation."""

    def scorer(case: Case, output: str) -> Score:
        record = parse_record(output)
        ok = record is not None and field_matches(field, case.expected, record)
        return Score(f"field_{field}", float(ok))

    return scorer


FIELD_SCORERS = [field_scorer(f) for f in ("symptoms", "medications", "allergies", "plan")]
ALL_SCORERS = [valid_json, schema_valid, med_precision, med_recall, med_f1, no_invented_meds, *FIELD_SCORERS]
