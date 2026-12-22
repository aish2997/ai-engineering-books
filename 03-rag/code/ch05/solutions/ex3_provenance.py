"""Exercise 3: provenance for every clause.

Run from the code/ folder:  python -m ch05.solutions.ex3_provenance

Prints the page and section path the parser recorded for each clause, and
builds the citation string a lawyer would see. Clause 8.2 starts on page 1
and ends on page 2; the parser records the page where it starts.
"""

from ch05.layout_parse import parse


def citation(doc_id: str, element) -> str:
    where = " > ".join(element.section_path + ([element.label] if element.label else []))
    return f"{doc_id}, {where}, p. {element.page}"


if __name__ == "__main__":
    doc = parse()
    for element in doc.elements:
        if element.kind in ("paragraph", "table") and element.section_path:
            print(citation(doc.doc_id, element))
