"""Run with `python smoke_test.py` from the code/ folder to check the setup."""
from common import get_model
from ragkit import BM25Index, VectorIndex, answer, chunk_corpus, load_corpus, load_questions, mrr, reader_model, recall_at_k

docs = load_corpus()
chunks = chunk_corpus(docs)
questions = [q for q in load_questions() if q["doc_id"]]
print(f"{len(docs)} reports, {len(chunks)} chunks, {len(questions)} answerable questions")

for name, index in [("keyword (BM25)", BM25Index(chunks)), ("vector (toy embedder)", VectorIndex(chunks))]:
    results = [index.search(q["question"], k=5) for q in questions]
    recall = sum(recall_at_k(h, q) for h, q in zip(results, questions)) / len(questions)
    rank = sum(mrr(h, q) for h, q in zip(results, questions)) / len(questions)
    print(f"{name:22s} recall@5 {recall:.2f}   MRR {rank:.2f}")

model = get_model(reader_model())
q = next(x for x in questions if x["kind"] == "figure")
result = answer(model, q["question"], BM25Index(chunks).search(q["question"], k=3))
print("Q:", q["question"])
print("A:", result.text)
print("expected:", q["answer"])
print("ok")
