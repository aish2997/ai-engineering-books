"""A parsing step that can be re-run.

Run from the code/ folder:  python -m ch05.pipeline

Each parsed document is stored as JSON next to a small record: the hash of
the source file, the parser's name and version, and whether the parse
passed the structure checks. On a later run a document is parsed again
only if its file changed or the parser did. Raw files are never altered,
so a better parser can always be run over everything.
"""

from __future__ import annotations

import hashlib
import json
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from ch05.layout_parse import PARSER_VERSION, parse
from ch05.naive_extract import PDF, naive_text
from ch05.quality_check import passes


@dataclass
class Parser:
    name: str
    version: str
    run: Callable[[Path], tuple[str, dict]]  # returns (markdown or text, structured record)


def ingest(source: Path, parser: Parser, store: Path) -> str:
    """Parse `source` into `store` unless an up-to-date parse is already there. Returns what happened."""
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    record_path = store / f"{source.stem}.record.json"
    wanted = {"source_sha256": digest, "parser": parser.name, "parser_version": parser.version}
    if record_path.exists():
        record = json.loads(record_path.read_text())
        if all(record.get(key) == value for key, value in wanted.items()):
            return "skipped (file and parser unchanged)"
    text, structured = parser.run(source)
    ok = passes(text)
    (store / f"{source.stem}.parsed.json").write_text(json.dumps({"text": text, **structured}, indent=1))
    record_path.write_text(json.dumps({**wanted, "passed_checks": ok}, indent=1))
    return f"parsed with {parser.name} v{parser.version}: " + ("passed checks" if ok else "FAILED checks, held back from indexing")


NAIVE = Parser("pypdf-plain", "1", lambda path: (naive_text(path), {}))
LAYOUT = Parser("layout", PARSER_VERSION, lambda path: ((doc := parse(path)).to_markdown(), doc.to_dict()))


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as folder:
        store = Path(folder)
        print("run 1:", ingest(PDF, NAIVE, store))
        print("run 2:", ingest(PDF, NAIVE, store))
        print("run 3:", ingest(PDF, LAYOUT, store))
        print("run 4:", ingest(PDF, LAYOUT, store))
        record = json.loads((store / f"{PDF.stem}.record.json").read_text())
        print("record:", record)
