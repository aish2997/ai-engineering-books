"""The same questions answered from the naive text and from the structured parse.

Run from the code/ folder:  python -m ch05.fee_question
"""

from __future__ import annotations

from common import get_model
from ragkit import BM25Index, Chunk, Doc, answer, chunk_doc

from ch05 import contract
from ch05.layout_parse import parse
from ch05.naive_extract import naive_text
from ch05.reader import fee_reader

QUESTIONS = [
    ("What is the monthly fee for Premium support in contract year 2?", "EUR 9,800"),
    ("What is the monthly fee for Premium support in contract year 3?", "EUR 10,300"),
    ("What is the monthly fee for Implementation service in contract year 2?", "not provided"),
    ("What is the monthly fee for Standard support in contract year 2?", "EUR 4,450"),
]


def window_chunks(doc_id: str, title: str, text: str, size: int = 120) -> list[Chunk]:
    """Fixed windows of `size` words, keeping line breaks. Chapter 6 covers chunking properly."""
    chunks: list[Chunk] = []
    current: list[str] = []
    count = 0
    for line in text.splitlines():
        current.append(line)
        count += len(line.split())
        if count >= size:
            chunks.append(Chunk(f"{doc_id}#w{len(chunks) + 1}", doc_id, title, "", "\n".join(current)))
            current, count = [], 0
    if current:
        chunks.append(Chunk(f"{doc_id}#w{len(chunks) + 1}", doc_id, title, "", "\n".join(current)))
    return chunks


def main() -> None:
    parsed = parse()
    naive = window_chunks(contract.DOC_ID, contract.TITLE, naive_text())
    structured = chunk_doc(Doc(parsed.doc_id, parsed.title, parsed.to_markdown(), parsed.meta), max_words=120)
    model = get_model(fee_reader())
    print(f"naive: {len(naive)} chunks    structured: {len(structured)} chunks\n")
    for name, chunks in [("naive", naive), ("structured", structured)]:
        index = BM25Index(chunks)
        right = 0
        print(f"== {name}")
        for question, expected in QUESTIONS:
            result = answer(model, question, index.search(question, k=3))
            ok = expected.removeprefix("EUR ") in result.text
            right += ok
            print(f"  Q: {question}\n  A: {result.text}\n     expected: {expected}  ->  {'right' if ok else 'WRONG'}")
        print(f"  {right} of {len(QUESTIONS)} right\n")


if __name__ == "__main__":
    main()
