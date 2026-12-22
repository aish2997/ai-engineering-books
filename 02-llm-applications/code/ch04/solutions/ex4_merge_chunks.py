"""Exercise 4: merge the records extracted from two chunks of one long transcript.

    python -m ch04.solutions.ex4_merge_chunks
"""

from ..schema_v2 import Medication, Record


def merge(parts: list[Record]) -> Record:
    symptoms: list[str] = []
    meds: dict[str, Medication] = {}
    for part in parts:
        symptoms += [s for s in part.symptoms if s not in symptoms]
        for med in part.medications:
            seen = meds.get(med.name)
            if seen is None:
                meds[med.name] = med.model_copy()
                continue
            if seen.dose and med.dose and seen.dose != med.dose:
                raise ValueError(f"chunks disagree on the dose of {med.name}: {seen.dose!r} and {med.dose!r}")
            if seen.dose is None and med.dose is not None:  # a later chunk supplied the dose
                seen.dose, seen.dose_evidence = med.dose, med.dose_evidence
            if seen.frequency == "not_stated":
                seen.frequency, seen.frequency_evidence = med.frequency, med.frequency_evidence
    return Record(
        symptoms=symptoms,
        medications=list(meds.values()),
        plan=" ".join(p.plan for p in parts if p.plan),
        follow_up=next((p.follow_up for p in reversed(parts) if p.follow_up), None),
    )


if __name__ == "__main__":
    first = Record(
        symptoms=["knee pain", "swelling"],
        medications=[Medication(name="ibuprofen", dose=None, dose_evidence=None, frequency="as_needed", frequency_evidence="when it's bad")],
        plan="No running for two weeks.",
        follow_up=None,
    )
    second = Record(
        symptoms=["swelling", "morning stiffness"],
        medications=[
            Medication(name="ibuprofen", dose="400 milligrams", dose_evidence="make that 400 milligrams of ibuprofen", frequency="not_stated", frequency_evidence=None),
            Medication(name="omeprazole", dose="20 milligrams", dose_evidence="omeprazole, 20 milligrams", frequency="once_daily", frequency_evidence="once a day"),
        ],
        plan="Physiotherapy referral.",
        follow_up="four weeks",
    )
    merged = merge([first, second])
    print("symptoms:", merged.symptoms)
    for med in merged.medications:
        print(f"{med.name}: dose={med.dose!r} frequency={med.frequency}")
    print("plan:", merged.plan, "| follow-up:", merged.follow_up)
