"""The graph's schema: which kinds of node and edge may exist. Decided before any extraction."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel

ENTITY_TYPES = ("Company", "Person")

# relationship type -> (type of the node it starts at, type of the node it points to, what it means)
RELATIONS: dict[str, tuple[str, str, str]] = {
    "BOARD_MEMBER_OF": ("Person", "Company", "the person sits on the company's board of directors"),
    "EXECUTIVE_OF": ("Person", "Company", "the person holds a named management role at the company (property: role)"),
    "SUBSIDIARY_OF": ("Company", "Company", "the first company is owned by the second"),
    "SUPPLIES": ("Company", "Company", "the first company sells goods or services to the second; "
                                       "'B is a customer of A' is written as A SUPPLIES B"),
}


class Triple(BaseModel):
    """One extracted relationship, with the sentence it was read from."""

    subject: str
    subject_type: Literal["Company", "Person"]
    predicate: str  # checked against RELATIONS by `check`, so that a bad value is counted, not a parse error
    object: str
    object_type: Literal["Company", "Person"]
    evidence: str
    role: str = ""
    source: str = ""  # filing id, filled in by the pipeline, never by the model


def check(triple: Triple, filing_text: str) -> str:
    """Return "" if the triple may enter the graph, else the reason it may not."""
    if triple.predicate not in RELATIONS:
        return "relationship type not in schema"
    start, end, _ = RELATIONS[triple.predicate]
    if (triple.subject_type, triple.object_type) != (start, end):
        return "wrong node types for this relationship"
    if triple.evidence not in filing_text:
        return "evidence is not a quote from the filing"
    if triple.subject not in triple.evidence or triple.object not in triple.evidence:
        return "evidence does not mention both ends"
    return ""
