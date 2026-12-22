"""Naive extraction: ask pypdf for the text of each page and join it.

Run from the code/ folder:  python -m ch05.naive_extract
"""

from __future__ import annotations

from pathlib import Path

from pypdf import PdfReader

PDF = Path(__file__).parent / "data" / "halden-msa.pdf"


def naive_text(path: Path = PDF) -> str:
    reader = PdfReader(str(path))
    return "\n".join(page.extract_text() for page in reader.pages)


if __name__ == "__main__":
    text = naive_text()
    lines = text.splitlines()
    print(f"{len(PdfReader(str(PDF)).pages)} pages, {len(lines)} lines, {len(text.split())} words\n")
    print("--- page 1, lines 5 to 16 ---")
    print("\n".join(lines[4:16]))
    start = next(i for i, line in enumerate(lines) if line.startswith("Schedule 1"))
    print("\n--- the schedule ---")
    print("\n".join(lines[start:start + 9]))
