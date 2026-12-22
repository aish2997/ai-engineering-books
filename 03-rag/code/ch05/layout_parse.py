"""A layout-aware parser for the contract, built on word positions.

Run from the code/ folder:  python -m ch05.layout_parse

pdfplumber gives every word with its coordinates, font and size. From
those this module rebuilds what the page meant:

1. tables come from the ruling lines, cell by cell, so an empty cell stays
   an empty cell;
2. lines that repeat on every page (header, footer) are dropped, after the
   page number is read from them;
3. the two columns are read left then right, not line by line across;
4. bold numbered lines become headings, clause numbers start paragraphs,
   and words hyphenated at a line end are joined;
5. small raised digits become footnote markers, and the small text at the
   foot of the page becomes the footnote.

It is written for this family of documents. A general parser needs a
trained layout model; see the Docling walkthrough.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import pdfplumber

PDF = Path(__file__).parent / "data" / "halden-msa.pdf"
PARSER = "layout"
PARSER_VERSION = "2"

SMALL = 6.5  # points; anything smaller is a superscript
BODY_SIZE = 8.5  # anything smaller (and not superscript) is a footnote, header or footer


@dataclass
class Element:
    kind: str  # "title", "heading", "paragraph", "table" or "footnote"
    text: str
    page: int
    section_path: list[str] = field(default_factory=list)
    label: str = ""  # clause number or footnote marker
    rows: list[list[str]] = field(default_factory=list)  # for tables: header row first


@dataclass
class ParsedDoc:
    doc_id: str
    title: str
    meta: dict[str, Any]
    elements: list[Element]

    def to_markdown(self) -> str:
        parts = []
        for e in self.elements:
            if e.kind == "title":
                parts.append(f"# {e.text}")
            elif e.kind == "heading":
                parts.append(f"## {e.text}")
            elif e.kind == "table":
                rows = ["| " + " | ".join(row) + " |" for row in e.rows]
                rows.insert(1, "|" + " --- |" * len(e.rows[0]))
                parts.append("\n".join(rows))
            elif e.kind == "footnote":
                parts.append(f"[^{e.label}]: {e.text}")
            else:
                parts.append(e.text)
        return "\n\n".join(parts) + "\n"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class Line:
    page: int
    top: float
    x0: float
    x1: float
    text: str
    bold: bool
    size: float


def _lines(words: list[dict], page: int, gap: float = 14.0) -> list[Line]:
    """Group words into visual lines, cutting a line where there is a wide horizontal gap."""
    rows: dict[int, list[dict]] = {}
    for w in sorted(words, key=lambda w: (w["top"], w["x0"])):
        key = next((k for k in rows if abs(k - w["top"]) < 3), None)
        rows.setdefault(round(w["top"]) if key is None else key, []).append(w)
    out = []
    for row in rows.values():
        row.sort(key=lambda w: w["x0"])
        segment = [row[0]]
        for w in row[1:] + [None]:
            if w is not None and w["x0"] - segment[-1]["x1"] < gap:
                segment.append(w)
                continue
            out.append(Line(page, segment[0]["top"], segment[0]["x0"], segment[-1]["x1"],
                            " ".join(s["text"] for s in segment), "Bold" in segment[0]["fontname"], segment[0]["size"]))
            segment = [w] if w is not None else []
    return sorted(out, key=lambda line: (line.top, line.x0))


def _pattern(line: Line) -> tuple[str, int]:
    """A line's text with digits masked, and its height on the page: equal for a repeated header."""
    return re.sub(r"\d+", "#", line.text), round(line.top)


def _table_rows(table: Any, words: list[dict]) -> tuple[list[list[str]], list[str]]:
    """Read a ruled table cell by cell. Returns the rows and the footnote markers seen."""
    rows, markers = [], []
    for row in table.rows:
        cells = []
        for box in row.cells:
            if box is None:
                cells.append("")
                continue
            x0, top, x1, bottom = box
            inside = [w for w in words if x0 <= (w["x0"] + w["x1"]) / 2 <= x1 and top <= (w["top"] + w["bottom"]) / 2 <= bottom]
            text = " ".join(w["text"] for w in inside if w["size"] >= SMALL)
            for w in inside:
                if w["size"] < SMALL:
                    markers.append(w["text"])
                    text += f" [^{w['text']}]"
            cells.append(text)
        rows.append(cells)
    return rows, markers


def _in_box(w: dict, box: tuple[float, float, float, float]) -> bool:
    return box[0] - 1 <= w["x0"] and w["x1"] <= box[2] + 1 and box[1] - 1 <= w["top"] and w["bottom"] <= box[3] + 1


def parse(path: Path = PDF) -> ParsedDoc:
    pages = []  # per page: (lines, tables)
    with pdfplumber.open(str(path)) as pdf:
        mid = pdf.pages[0].width / 2
        for number, page in enumerate(pdf.pages, start=1):
            words = page.extract_words(extra_attrs=["fontname", "size"])
            tables = []
            for table in page.find_tables():
                rows, _ = _table_rows(table, words)
                tables.append((table.bbox[1], rows))
                words = [w for w in words if not _in_box(w, table.bbox)]
            pages.append((_lines(words, number), tables))

    # Header and footer: the same text (digits aside) at the same height on every page.
    seen: dict[tuple[str, int], int] = {}
    for lines, _ in pages:
        for key in {_pattern(line) for line in lines}:
            seen[key] = seen.get(key, 0) + 1
    repeated = {key for key, count in seen.items() if count == len(pages) and len(pages) > 1}
    furniture = [line.text for lines, _ in pages for line in lines if _pattern(line) in repeated]

    # Put every page's lines into reading order.
    stream: list[Line | tuple[int, list[list[str]]]] = []
    footnotes: list[Line] = []
    for number, (lines, tables) in enumerate(pages, start=1):
        lines = [line for line in lines if _pattern(line) not in repeated]
        notes = [line for line in lines if line.size < BODY_SIZE]
        footnotes += notes
        lines = [line for line in lines if line.size >= BODY_SIZE]
        right = [line for line in lines if line.x0 > mid]
        band = (min(l.top for l in right), max(l.top for l in right)) if right else (0.0, -1.0)
        above = [l for l in lines if l.top < band[0] - 1]
        left = [l for l in lines if band[0] - 1 <= l.top <= band[1] + 1 and l.x0 <= mid]
        below: list[Any] = [l for l in lines if l.top > band[1] + 1]
        below += [(number, rows, top) for top, rows in tables]
        below.sort(key=lambda item: item[2] if isinstance(item, tuple) else item.top)
        stream += above + left + right
        stream += [(item[0], item[1]) if isinstance(item, tuple) else item for item in below]

    # Turn the ordered lines into elements.
    elements: list[Element] = []
    section: list[str] = []
    open_paragraph: Element | None = None
    last: Line | None = None
    for item in stream:
        if isinstance(item, tuple):
            elements.append(Element("table", "", item[0], list(section), rows=item[1]))
            open_paragraph, last = None, None
            continue
        line = item
        clause = re.match(r"(\d+\.\d+) ", line.text)
        if line.size >= 13:
            elements.append(Element("title", line.text.title(), line.page))
            open_paragraph = None
        elif line.bold:
            section = [line.text]
            elements.append(Element("heading", line.text, line.page, list(section)))
            open_paragraph = None
        elif clause or open_paragraph is None or (last and line.page == last.page and line.top - last.top > 18 and line.x0 == last.x0):
            open_paragraph = Element("paragraph", line.text, line.page, list(section), label=clause.group(1) if clause else "")
            elements.append(open_paragraph)
        elif open_paragraph.text.endswith("-") and line.text[:1].islower():
            open_paragraph.text = open_paragraph.text[:-1] + line.text  # undo line-end hyphenation
        else:
            open_paragraph.text += " " + line.text
        last = line

    # Footnotes: a small marker followed by small text at the foot of a page.
    for line in footnotes:
        marker = re.match(r"(\d+) (.*)", line.text)
        if marker:
            elements.append(Element("footnote", marker.group(2), line.page, list(section), label=marker.group(1)))
        elif elements and elements[-1].kind == "footnote":
            elements[-1].text += " " + line.text

    text = " ".join(e.text for e in elements)
    title = next((e.text for e in elements if e.kind == "title"), path.stem)
    doc_id = next((m.group(0) for f in furniture if (m := re.search(r"[A-Z]{2,5}-\d{4}-\d{3,5}", f))), path.stem)
    date = re.search(r"made on (\d{1,2} [A-Z][a-z]+ \d{4})", text)
    meta = {
        "source_file": path.name,
        "source_sha256": hashlib.sha256(path.read_bytes()).hexdigest()[:16],
        "pages": len(pages),
        "effective_date": date.group(1) if date else None,
        "parser": PARSER,
        "parser_version": PARSER_VERSION,
    }
    return ParsedDoc(doc_id, title, meta, elements)


if __name__ == "__main__":
    doc = parse()
    print(doc.doc_id, "|", doc.title, "|", doc.meta)
    print()
    print(doc.to_markdown())
