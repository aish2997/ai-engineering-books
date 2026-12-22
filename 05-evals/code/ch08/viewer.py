"""A terminal trace viewer and annotator.

    python -m ch08.viewer                    # read un-noted traces, type a note for each
    python -m ch08.viewer --only fail        # failing traces only
    python -m ch08.viewer --show t-0042      # print one trace and exit
    python -m ch08.viewer --notes data/notes.jsonl --show t-0042   # also show an existing note

Notes go to ch08/data/my_notes.jsonl (one JSON object per line) after every
trace, so you can quit at any time and carry on later.
"""

from __future__ import annotations

import argparse
import json
import textwrap
from pathlib import Path
from typing import Any

DATA = Path(__file__).parent / "data"
WIDTH = 96


def load_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _block(label: str, text: str) -> str:
    """One labelled field, wrapped but never shortened: cut-off text is evidence."""
    indent = " " * 12
    wrapped = textwrap.fill(text, WIDTH, initial_indent=indent, subsequent_indent=indent) or indent
    return f"  {label:<10}{wrapped[12:]}"


def render(trace: dict[str, Any]) -> str:
    verdict = "PASS" if trace["scores"]["correct"] else "FAIL"
    lines = [
        "=" * WIDTH,
        f"{trace['id']}   {verdict}   {trace['timestamp']}   tags: {', '.join(trace['tags'])}",
        "=" * WIDTH,
        _block("customer", trace["input"]),
    ]
    for i, s in enumerate(trace["steps"], start=1):
        lines.append(f"- step {i}: {s['name']} ({s['type']})")
        if s["type"] == "tool":
            lines.append(_block("args", json.dumps(s["input"])))
            lines.append(_block("result", f"[{len(s['output'])} chars] {s['output']}"))
        elif s["type"] == "retrieval":
            for doc in s["output"]:
                lines.append(_block("document", f"[{doc['title']}] {doc['text']}"))
        elif s["name"] == "answer":
            for part in s["input"].split("\n\n"):
                heading, _, body = part.partition(":\n")
                lines.append(_block("prompt", f"{heading}: {body}"))
        else:
            lines.append(_block("output", s["output"]))
    lines.append("-" * WIDTH)
    lines.append(_block("ANSWER", trace["output"]))
    return "\n".join(lines)


def save_notes(notes: dict[str, str], path: Path) -> None:
    path.write_text("".join(json.dumps({"trace_id": k, "note": v}) + "\n" for k, v in notes.items()))


def annotate(traces: list[dict], notes_path: Path) -> None:
    notes = {n["trace_id"]: n["note"] for n in load_jsonl(notes_path)}
    todo = [t for t in traces if t["id"] not in notes]
    print(f"{len(traces) - len(todo)} of {len(traces)} traces already have a note.")
    for n, trace in enumerate(todo, start=1):
        print(render(trace))
        try:
            note = input(f"[{n}/{len(todo)}] first thing that went wrong ('ok' if nothing, s = skip, q = quit) > ").strip()
        except EOFError:
            break
        if note == "q":
            break
        if note in ("", "s"):
            continue
        notes[trace["id"]] = note
        save_notes(notes, notes_path)
    print(f"{len(notes)} notes in {notes_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--traces", type=Path, default=DATA / "traces.jsonl")
    parser.add_argument("--notes", type=Path, default=DATA / "my_notes.jsonl")
    parser.add_argument("--only", choices=["fail", "pass"])
    parser.add_argument("--show", metavar="TRACE_ID")
    args = parser.parse_args()

    traces = load_jsonl(args.traces)
    if args.only:
        traces = [t for t in traces if bool(t["scores"]["correct"]) == (args.only == "pass")]
    if args.show:
        trace = next(t for t in traces if t["id"] == args.show)
        print(render(trace))
        note = {n["trace_id"]: n["note"] for n in load_jsonl(args.notes)}.get(args.show)
        if note:
            print(_block("NOTE", note))
        return
    annotate(traces, args.notes)


if __name__ == "__main__":
    main()
