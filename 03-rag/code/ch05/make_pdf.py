"""Build data/halden-msa.pdf from contract.py.

Run from the code/ folder:  python -m ch05.make_pdf

Two pages, two columns of numbered clauses, a header and footer on every
page, a ruled fee table with empty cells, and a footnote. The file is the
same on every run (reportlab's `invariant` mode fixes the dates and ids).

One deliberate choice: each page is painted from top to bottom, one visual
line at a time, the way a line-by-line renderer writes it. A PDF may store
its text in any order; this order is a common one, and it is what makes
naive extraction interleave the two columns.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from reportlab.lib.pagesizes import A4
from reportlab.pdfbase.pdfmetrics import stringWidth
from reportlab.pdfgen import canvas

from ch05 import contract as c

OUT = Path(__file__).parent / "data" / "halden-msa.pdf"
W, H = A4
MARGIN = 54.0
GUTTER = 24.0
COL_W = (W - 2 * MARGIN - GUTTER) / 2
COL_X = [MARGIN, MARGIN + COL_W + GUTTER]
BODY, BOLD = "Helvetica", "Helvetica-Bold"
SIZE, LEAD = 9.0, 12.0

# Where a long word may be broken at the end of a line.
HYPHENS = {
    "functionality": "function-ality", "implementation": "implemen-tation", "successive": "succes-sive",
    "maintenance": "mainte-nance", "confidential": "confi-dential", "consequential": "conse-quential",
    "indemnification": "indemni-fication", "intellectual": "intel-lectual", "terminate": "termi-nate",
    "immediately": "immedi-ately", "jurisdiction": "juris-diction", "information": "infor-mation",
    "availability": "avail-ability", "anniversary": "anni-versary", "reasonable": "reason-able",
    "obligations": "obli-gations", "termination": "termi-nation", "Agreement": "Agree-ment",
}


@dataclass
class Item:
    x: float
    y: float
    text: str
    font: str = BODY
    size: float = SIZE


def wrap(text: str, width: float, font: str = BODY, size: float = SIZE) -> list[str]:
    """Greedy word wrap that hyphenates a listed word when its first half fits."""
    lines: list[str] = []
    current = ""
    for word in text.split():
        trial = f"{current} {word}".strip()
        if stringWidth(trial, font, size) <= width:
            current = trial
            continue
        bare = word.rstrip(".,")
        if bare in HYPHENS:
            head, tail = HYPHENS[bare].split("-")
            if stringWidth(f"{current} {head}-".strip(), font, size) <= width:
                lines.append(f"{current} {head}-".strip())
                current = tail + word[len(bare):]
                continue
        lines.append(current)
        current = word
    if current:
        lines.append(current)
    return lines


def clause_lines() -> list[tuple[str, str]]:
    """The contract body as (font, text) lines of one column's width. "" is a blank line."""
    out: list[tuple[str, str]] = []
    for number, heading, clauses in c.SECTIONS:
        out.append((BOLD, f"{number}. {heading}"))
        for clause_no, text in clauses:
            out += [(BODY, line) for line in wrap(f"{clause_no} {text}", COL_W)]
        out.append((BODY, ""))
    return out[:-1]


def split_columns(lines: list[tuple[str, str]], per_column: int) -> list[list[tuple[str, str]]]:
    """Cut the line list into columns, never leaving a heading at the foot of one."""
    columns: list[list[tuple[str, str]]] = []
    rest = list(lines)
    while rest:
        cut = min(per_column, len(rest))
        while cut < len(rest) and cut > 1 and rest[cut - 1][0] == BOLD:
            cut -= 1
        column, rest = rest[:cut], rest[cut:]
        while rest and not rest[0][1]:
            rest.pop(0)
        columns.append(column)
    return columns


def column_items(columns: list[list[tuple[str, str]]], top: float) -> list[Item]:
    items = []
    for x, column in zip(COL_X, columns):
        for n, (font, text) in enumerate(column):
            if text:
                items.append(Item(x, top - n * LEAD, text, font))
    return items


def build() -> Path:
    page1_lines = 30
    columns = split_columns(clause_lines(), page1_lines)
    assert len(columns) <= 4, "the contract no longer fits on two pages"
    # Balance the two columns of page 2 so the table can sit under them.
    rest = [line for column in columns[2:] for line in column + [(BODY, "")]]
    half = (len(rest) + 1) // 2
    page2 = split_columns(rest, half) if rest else []

    pages: list[tuple[list[Item], list[tuple[float, float, float, float]]]] = []

    # --- page 1: title, preamble, two columns
    items = [Item(MARGIN, H - 96, c.TITLE.upper(), BOLD, 14)]
    y = H - 118
    for line in wrap(c.PREAMBLE, W - 2 * MARGIN):
        items.append(Item(MARGIN, y, line))
        y -= LEAD
    items += column_items(columns[:2], y - LEAD)
    pages.append((items, []))

    # --- page 2: two columns, then the schedule
    top = H - 96
    items = column_items(page2, top)
    y = top - (max(len(col) for col in page2) + 1) * LEAD
    items.append(Item(MARGIN, y, c.SCHEDULE_TITLE, BOLD, 11))
    y -= 16
    items.append(Item(MARGIN, y, c.SCHEDULE_NOTE))
    y -= 10
    rules: list[tuple[float, float, float, float]] = []
    widths = [190.0, 99.0, 99.0, 99.0]
    xs = [MARGIN]
    for width in widths:
        xs.append(xs[-1] + width)
    row_h = 18.0
    table_top = y
    for r, row in enumerate([c.FEE_HEADER] + c.FEE_ROWS):
        baseline = table_top - r * row_h - 12
        for col, cell in enumerate(row):
            if not cell:
                continue
            font = BOLD if r == 0 else BODY
            if col == 0:
                items.append(Item(xs[0] + 5, baseline, cell, font))
            else:  # numbers are right-aligned
                right = xs[col + 1] - 14
                x = right - stringWidth(cell, font, SIZE)
                items.append(Item(x, baseline, cell, font))
                if r and (row[0], c.FEE_HEADER[col]) == c.FOOTNOTE_CELL:
                    items.append(Item(right + 0.5, baseline + 3.5, "1", BODY, 5.5))
    n_rows = len(c.FEE_ROWS) + 1
    for r in range(n_rows + 1):
        rules.append((xs[0], table_top - r * row_h, xs[-1], table_top - r * row_h))
    for x in xs:
        rules.append((x, table_top, x, table_top - n_rows * row_h))
    foot_y = 92.0
    rules.append((MARGIN, foot_y + 12, MARGIN + 90, foot_y + 12))
    items.append(Item(MARGIN, foot_y + 3, "1", BODY, 5.5))
    for n, line in enumerate(wrap(c.FOOTNOTE, W - 2 * MARGIN - 6, BODY, 7.5)):
        items.append(Item(MARGIN + 5, foot_y - n * 9.5, line, BODY, 7.5))
    pages.append((items, rules))

    OUT.parent.mkdir(exist_ok=True)
    pdf = canvas.Canvas(str(OUT), pagesize=A4, invariant=1)
    pdf.setTitle(f"{c.TITLE} {c.DOC_ID}")
    pdf.setAuthor(c.SUPPLIER)
    for number, (items, rules) in enumerate(pages, start=1):
        items.append(Item(MARGIN, H - 50, c.HEADER, BODY, 7.5))
        items.append(Item(MARGIN, 44, c.FOOTER, BODY, 7.5))
        page_label = f"Page {number} of {len(pages)}"
        items.append(Item(W - MARGIN - stringWidth(page_label, BODY, 7.5), 44, page_label, BODY, 7.5))
        pdf.setLineWidth(0.5)
        for x1, y1, x2, y2 in rules:
            pdf.line(x1, y1, x2, y2)
        for item in sorted(items, key=lambda i: (-round(i.y), i.x)):  # top to bottom, left to right
            pdf.setFont(item.font, item.size)
            pdf.drawString(item.x, item.y, item.text)
        pdf.showPage()
    pdf.save()
    return OUT


if __name__ == "__main__":
    path = build()
    print(f"wrote {path.relative_to(Path(__file__).parent.parent)} ({path.stat().st_size:,} bytes)")
