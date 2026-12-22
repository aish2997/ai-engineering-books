"""Exercise 2: the fee table as records, one per filled cell.

Run from the code/ folder:  python -m ch05.solutions.ex2_table_records

Each record is a sentence that stands on its own, so it can be retrieved
and read without the rest of the table. Empty cells become explicit
"not provided" records, so the absence is searchable too.
"""

from ch05.layout_parse import parse


def table_records(rows: list[list[str]], unit: str = "EUR per month") -> list[dict]:
    header, records = rows[0], []
    for row in rows[1:]:
        for column, cell in zip(header[1:], row[1:]):
            value = cell.split(" [^")[0]
            records.append({
                "service": row[0], "period": column, "fee": value or None,
                "text": (f"{row[0]}, {column}: {value} {unit}." if value else f"{row[0]}, {column}: not provided."),
            })
    return records


if __name__ == "__main__":
    table = next(e for e in parse().elements if e.kind == "table")
    records = table_records(table.rows)
    print(len(records), "records")
    for record in records[6:12]:
        print(" ", record["text"])
    hit = next(r for r in records if r["service"] == "Premium support" and r["period"] == "Year 2")
    print("\nPremium support, Year 2 ->", hit["fee"])
