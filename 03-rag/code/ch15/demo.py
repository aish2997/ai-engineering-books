"""A guided run through the capstone.  Run from code/:  python -m ch15.demo"""

from __future__ import annotations

from dataclasses import replace

from common import ScriptedModel
from ragkit import load_corpus

from .answering import verify
from .ingest import build_store
from .pipeline import Final, Kvartal
from .tenancy import PUBLIC, Caller

MAJA = Caller("maja", "fjord-capital")


def show(final: Final) -> None:
    print(f"Q: {final.record.question}")
    if final.standalone != final.record.question:
        print(f"   rewritten: {final.standalone}")
    print(f"A: [{final.status}, {final.route} route] {final.text}")
    if final.reason:
        print(f"   reason: {final.reason}")
    if final.sql:
        print(f"   sql: {final.sql}")
    for c in final.citations:
        print(f"   cites {c.doc_id}, section {c.section!r}, characters {c.start}-{c.end}, document version {c.doc_version}")
    print(final.record.table())
    print()


def main() -> None:
    print("== 1. Ingestion ==")
    store = build_store()
    print(f"{len(store.docs)} documents, {len(store.chunks)} chunks, {store.embedder.misses} texts embedded")
    chunk = store.chunks["NORD-2025-Q3#costs-and-margins-1"]
    print(chunk.id, chunk.meta)
    doc = next(d for d in load_corpus() if d.id == "NORD-2025-Q3")
    print("same report again:   ", store.ingest(doc, PUBLIC), "embedded so far:", store.embedder.misses)
    restated = replace(doc, text=doc.text.replace("The gross margin was 39.1 percent", "The gross margin was 39.4 percent"))
    print("restated gross margin:", store.ingest(restated, PUBLIC), "embedded so far:", store.embedder.misses)
    print("chunk id unchanged, new version:", store.chunks[chunk.id].meta["doc_version"], "\n")

    system = Kvartal(build_store())
    print("== 2. A paraphrase question the baseline gets wrong ==")
    show(system.ask(MAJA, "How much did Brenna sell in Q2 2025?"))

    print("== 3. A follow-up ==")
    first = system.ask(MAJA, "What was Nordholm's gross margin in the third quarter of 2025?")
    show(system.ask(MAJA, "And the quarter before?", history=[first.standalone]))

    print("== 4. A computed question, with a repair ==")
    show(system.ask(MAJA, "Which company added the most employees over 2025?"))

    print("== 5. The router sends a text question to SQL, and the system recovers ==")
    show(system.ask(MAJA, "What is the total value of Kaldera's manufacturing deal with the American biotech?"))

    print("== 6. An unanswerable question ==")
    show(system.ask(MAJA, "What is Vintra Software's share price?"))

    print("== 7. Another tenant's note ==")
    show(system.ask(MAJA, "What target price does Alder Invest have for Vintra?"))
    show(system.ask(Caller("omar", "alder-invest"), "What target price does Alder Invest have for Vintra?"))

    print("== 8. Citations a careless model might produce ==")
    hits = system.retriever.keyword(MAJA, "Nordholm gross margin third quarter 2025", k=3)
    chunks = [h.chunk for h in hits]
    for text in [
        "The gross margin was 39.1 percent. [NORD-2025-Q3#costs-and-margins-1]",
        "The gross margin was 39.7 percent. [NORD-2025-Q3#costs-and-margins-1]",
        "The gross margin was 39.1 percent. [NORD-2025-Q3#margins-1]",
        "The gross margin improved to 39.1 percent. [NORD-2025-Q3#costs-and-margins-1]",
        "The gross margin was 39.1 percent.",
    ]:
        citation, problem = verify(text, chunks, system.store.docs)
        print(f"  {'ok  ' if citation else 'FAIL'} {text}\n       {problem or f'characters {citation.start}-{citation.end} of {citation.doc_id}'}")

    careless = ScriptedModel.replay(["The gross margin was 39.7 percent. [NORD-2025-Q3#costs-and-margins-1]"] * 2)
    final = Kvartal(system.store, reader=careless).ask(MAJA, "What was Nordholm's gross margin in the third quarter of 2025?")
    print(f"\n  the pipeline with that model: [{final.status}] {final.reason}")


if __name__ == "__main__":
    main()
