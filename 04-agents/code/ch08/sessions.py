"""One-shot runs and stateful sessions, and getting files in and out.

Run from the code/ folder:  python -m ch08.sessions
"""

from __future__ import annotations

from .sandbox import LocalSandbox, run_once

ORDERS_CSV = "order_id,total_cents\nA-1,2163\nA-2,7035\nA-3,1299\nA-4,16000\n"

STEP_1 = """import csv, json
rows = list(csv.DictReader(open("orders.csv")))
totals = [int(r["total_cents"]) for r in rows]
json.dump({"orders": len(totals), "revenue_cents": sum(totals)}, open("summary.json", "w"))
print("wrote summary.json")"""

STEP_2 = """import json
summary = json.load(open("summary.json"))
print(f"average order: {summary['revenue_cents'] // summary['orders']} cents")"""


def main() -> None:
    print("One-shot: every run gets a new, empty sandbox")
    first = run_once(STEP_1, files={"orders.csv": ORDERS_CSV})
    print("  step 1:", first.stdout.strip())
    second = run_once(STEP_2)
    print("  step 2:", second.stderr.strip().splitlines()[-1])

    print("\nSession: one sandbox for the whole task")
    with LocalSandbox() as session:
        session.write_file("orders.csv", ORDERS_CSV)  # file in
        print("  step 1:", session.run_python(STEP_1).stdout.strip())
        print("  step 2:", session.run_python(STEP_2).stdout.strip())
        print("  result out:", session.read_file("summary.json"))  # file out
        print("  variables do not carry over:", session.run_python("print(totals)").stderr.strip().splitlines()[-1])
        root = session.root
    print("  after close, the directory exists:", root.exists())


if __name__ == "__main__":
    main()
