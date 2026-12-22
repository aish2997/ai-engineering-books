"""Exercise 1: pypdf's layout mode, through the same quality check.

Run from the code/ folder:  python -m ch05.solutions.ex1_layout_mode

Layout mode places text by its coordinates, so the two columns sit side by
side as they do on the page. A reader that goes line by line still reads
across the gutter, so the clause order is as wrong as in plain mode. What
it adds is the wide run of spaces between the columns, which a few lines
of code can use to cut each line in two.
"""

from pypdf import PdfReader

from ch05.naive_extract import PDF
from ch05.quality_check import report


def layout_text() -> str:
    return "\n".join(page.extract_text(extraction_mode="layout") for page in PdfReader(str(PDF)).pages)


def split_on_gutter(text: str, gap: int = 8) -> str:
    """Per page: left halves first, then right halves, cutting each line at a run of `gap` spaces."""
    out = []
    for page in text.split("\f"):
        left, right = [], []
        for line in page.splitlines():
            head, sep, tail = line.rstrip().partition(" " * gap)
            if sep and head.strip() and tail.strip():
                left.append(head.strip())
                right.append(tail.strip())
            elif line.startswith(" " * gap):
                right.append(line.strip())
            else:
                left.append(line.strip())
        out += left + right
    return "\n".join(out)


if __name__ == "__main__":
    text = layout_text()
    print("\n".join(text.splitlines()[6:10]))
    print()
    report("pypdf layout mode", text)
    print()
    report("layout mode, each line cut at the gutter", split_on_gutter(text))
