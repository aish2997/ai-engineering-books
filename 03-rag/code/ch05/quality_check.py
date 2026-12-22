"""Check a parse before anything is indexed.

Run from the code/ folder:  python -m ch05.quality_check

Two kinds of check:

* `structure_checks` needs no answer key, so it can run on every document:
  clause numbers in order and under their own heading, no repeated page furniture, no words still
  hyphenated across a line end, no digit glued to a word.
* `key_checks` compares the parse with a hand-made answer key for a sample
  of documents: every clause present as one unbroken passage, every table
  cell in the right row and column.
"""

from __future__ import annotations

import re
from collections import Counter

from ch05 import contract
from ch05.layout_parse import parse
from ch05.naive_extract import naive_text

_CLAUSE = re.compile(r"(?<![\d.])(\d{1,2}\.\d{1,2}) (?=[A-Z])")


def clause_numbers(text: str) -> list[str]:
    """Clause numbers in the order they appear: "4.2 The Supplier..." counts, "99.5 percent" does not."""
    return _CLAUSE.findall(text)


def _key(number: str) -> tuple[int, ...]:
    return tuple(int(part) for part in number.split("."))


def markdown_tables(text: str) -> list[list[list[str]]]:
    """Every pipe table in the text, as rows of cells, without the separator row."""
    tables: list[list[list[str]]] = []
    current: list[list[str]] = []
    for line in text.splitlines() + [""]:
        if line.strip().startswith("|"):
            cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
            if not all(set(cell) <= set("-: ") for cell in cells):
                current.append(cells)
        elif current:
            tables.append(current)
            current = []
    return tables


def wrong_heading(text: str) -> int:
    """Clauses whose nearest heading above is not their own section: 5.1 must sit under "## 5. ..."."""
    current, wrong = None, 0
    for line in text.splitlines():
        heading = re.match(r"#+ (\d+)\. ", line)
        if heading:
            current = int(heading.group(1))
        wrong += sum(1 for number in clause_numbers(line) if int(number.split(".")[0]) != current)
    return wrong


def structure_checks(text: str) -> dict[str, object]:
    found = clause_numbers(text)
    out_of_order = sum(1 for a, b in zip(found, found[1:]) if _key(b) <= _key(a))
    lines = [re.sub(r"\d+", "#", line.strip()) for line in text.splitlines() if len(line.strip()) > 15]
    repeated = [line for line, count in Counter(lines).items() if count > 1 and not line.startswith("|")]
    return {
        "clause numbers found": len(found),
        "clause numbers out of order": out_of_order,
        "repeated lines (header or footer)": len(repeated),
        "clauses under the wrong heading": wrong_heading(text),
        "words hyphenated across lines": len(re.findall(r"[a-z]-\n", text)),
        "digit glued to a word": len(re.findall(r"\b\d+[A-Za-z]{3,}\b|\b[A-Za-z]{3,}\d+\b", text)),
        "tables found": len(markdown_tables(text)),
    }


def key_checks(text: str) -> dict[str, str]:
    flat = " ".join(text.split())
    found = clause_numbers(text)
    present = sum(1 for number in contract.CLAUSE_NUMBERS if number in found)
    intact = sum(1 for _, _, clauses in contract.SECTIONS for number, body in clauses if f"{number} {body}" in flat)
    expected = [contract.FEE_HEADER] + contract.FEE_ROWS
    total = sum(len(row) for row in expected)
    tables = markdown_tables(text)
    got = tables[0] if tables else []
    cells = 0
    for r, row in enumerate(expected):
        for col, cell in enumerate(row):
            value = got[r][col] if r < len(got) and col < len(got[r]) else None
            if value is not None and re.sub(r"\s*\[\^\d+\]", "", value) == cell:
                cells += 1
    n = len(contract.CLAUSE_NUMBERS)
    return {
        "clauses present": f"{present} of {n}",
        "clauses intact (one unbroken passage)": f"{intact} of {n}",
        "table cells in the right place": f"{cells} of {total}",
        "footnote text present": "yes" if contract.FOOTNOTE in flat else "no",
    }


def report(name: str, text: str) -> None:
    print(f"== {name}")
    for label, value in {**structure_checks(text), **key_checks(text)}.items():
        print(f"  {label:40s} {value}")


def passes(text: str) -> bool:
    """The gate used by the pipeline: structure checks only, no answer key needed."""
    s = structure_checks(text)
    return (s["clause numbers found"] > 0 and s["clause numbers out of order"] == 0
            and s["clauses under the wrong heading"] == 0 and s["repeated lines (header or footer)"] == 0 and s["words hyphenated across lines"] == 0
            and s["digit glued to a word"] == 0)


if __name__ == "__main__":
    report("naive (pypdf)", naive_text())
    print()
    report("layout-aware", parse().to_markdown())
