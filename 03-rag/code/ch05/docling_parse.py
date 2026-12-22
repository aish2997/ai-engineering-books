"""The same contract through Docling.

Run from the code/ folder:  python -m ch05.docling_parse

Needs `pip install docling`. The first run downloads Docling's layout and
table models (a few hundred megabytes), so it needs a network connection.
"""

from __future__ import annotations

from pathlib import Path

from docling.document_converter import DocumentConverter

PDF = Path(__file__).parent / "data" / "halden-msa.pdf"


def docling_markdown(path: Path = PDF) -> str:
    result = DocumentConverter().convert(str(path))
    return result.document.export_to_markdown()


if __name__ == "__main__":
    print(docling_markdown())
