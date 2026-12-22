"""Exercise 1: make the must-not-invent check understand brand names.

    python -m ch05.solutions.ex1_aliases
"""

from ch05.scorers import norm_text

# generic name -> other names the same medicine goes by
ALIASES = {
    "paracetamol": ["acetaminophen", "tylenol", "panadol"],
    "salbutamol": ["albuterol", "ventolin"],
    "ibuprofen": ["advil", "nurofen"],
}


def names_for(name: str) -> set[str]:
    name = norm_text(name)
    for generic, others in ALIASES.items():
        if name == generic or name in others:
            return {generic, *others}
    return {name}


def invented_medications(transcript: str, record: dict) -> list[str]:
    text = transcript.lower()
    return [m["name"] for m in record["medications"] if not any(n in text for n in names_for(m["name"]))]


if __name__ == "__main__":
    transcript = "Patient: I take Ventolin when I'm wheezy, and Tylenol for headaches."
    record = {
        "medications": [
            {"name": "salbutamol", "dose": "2 puffs", "frequency": "as needed"},
            {"name": "paracetamol", "dose": "500 mg", "frequency": "as needed"},
            {"name": "amoxicillin", "dose": "500 mg", "frequency": "three times daily"},
        ]
    }
    print("invented:", invented_medications(transcript, record))
