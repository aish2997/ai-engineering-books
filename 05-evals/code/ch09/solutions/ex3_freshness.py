"""Exercise 3: fix the stale-document failure (q30) and prove it with the eval."""

from ch09.corpus import Chunk, load_chunks
from ch09.rag_report import attribute, run
from ch09.retrievers import ImprovedRetriever


def quarter_key(doc: str) -> tuple[str, str]:
    """('Nordwind Systems', 'Q3 FY2025') from the document title."""
    company, rest = doc.split(" Q", 1)
    return company, "Q" + rest.split(" earnings")[0]


class FreshnessFilter:
    """Drop a chunk when a newer document from the same company has the same section."""

    def __init__(self, inner: ImprovedRetriever, chunks: list[Chunk]) -> None:
        self.inner = inner
        self.name = f"{inner.name}+fresh"
        latest: dict[tuple[str, str], str] = {}
        for c in chunks:
            company, quarter = quarter_key(c.doc)
            latest[(company, c.heading)] = max(latest.get((company, c.heading), ""), quarter)
        self.stale = {c.id for c in chunks if quarter_key(c.doc)[1] < latest[(quarter_key(c.doc)[0], c.heading)]}

    def search(self, query: str, k: int = 5) -> list[str]:
        return [c for c in self.inner.search(query, k + len(self.stale)) if c not in self.stale][:k]


def main() -> None:
    chunks = load_chunks()
    for retriever in (ImprovedRetriever(chunks), FreshnessFilter(ImprovedRetriever(chunks), chunks)):
        result = run(retriever)
        q30 = next(r for r in result.results if r.case.id == "q30")
        print(f"{retriever.name:<16} correct {result.mean('correct'):.0%}   q30: {attribute(q30)}")
        print(f"    retrieved {q30.output.retrieved}")
        print(f"    answer    {q30.output.answer}")
    # A blanket rule like this is only right when newer always replaces older.
    # A question about what guidance was in Q2 needs the old chunk, so a real
    # system filters by the period the question asks about.


if __name__ == "__main__":
    main()
