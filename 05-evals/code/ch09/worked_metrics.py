"""The worked example from the chapter: one question, one ranked list."""

from ch09.metrics import dcg_at_k, ndcg_at_k, precision_at_k, recall_at_k, reciprocal_rank

# The retriever returned five chunks, best first.
ranked = ["nw-01", "nw-05", "nw-02", "nw-12", "nw-07"]
# A person labelled two chunks for this question: nw-02 holds the answer
# (grade 2) and nw-01 is related background (grade 1).
grades = {"nw-02": 2, "nw-01": 1}
answer_chunks = {c for c, g in grades.items() if g == 2}

print("ranked:", ranked)
print("grades:", grades)
for k in (1, 3, 5):
    print(
        f"k={k}  recall@{k} = {recall_at_k(ranked, answer_chunks, k):.2f}"
        f"   precision@{k} = {precision_at_k(ranked, answer_chunks, k):.2f}"
    )
print(f"reciprocal rank = {reciprocal_rank(ranked, answer_chunks):.3f}")

gains = [grades.get(c, 0) for c in ranked]
print("gains by position:", gains)
print(f"DCG@5   = {dcg_at_k(gains, 5):.3f}")
print(f"ideal   = {dcg_at_k(sorted(grades.values(), reverse=True), 5):.3f}")
print(f"nDCG@5  = {ndcg_at_k(ranked, grades, 5):.3f}")
