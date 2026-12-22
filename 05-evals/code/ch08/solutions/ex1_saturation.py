"""Exercise 1: when did new failure modes stop appearing?

    python -m ch08.solutions.ex1_saturation
"""

from __future__ import annotations

from pathlib import Path

from ch08.group_notes import load_jsonl

DATA = Path(__file__).parent.parent / "data"


def main() -> None:
    coded = load_jsonl(DATA / "coded.jsonl")  # already in the order the traces were read
    seen: list[str] = []
    print("traces read   modes seen   new in this batch")
    for start in range(0, len(coded), 10):
        new = []
        for row in coded[start : start + 10]:
            if row["mode"] not in seen:
                seen.append(row["mode"])
                new.append(row["mode"])
        print(f"{min(start + 10, len(coded)):>11}   {len(seen):>10}   {', '.join(new) or '-'}")


if __name__ == "__main__":
    main()
