"""Step 5: score the retrieval stage on its own, with no model call at all."""

from __future__ import annotations

from evalkit import Case

from .lexa import V1, V3, LexaConfig, retrieve
from .suite import load_split

K = 3


def retrieval_metrics(cfg: LexaConfig, cases: list[Case]) -> dict[str, float]:
    recall, complete, rr, wrong_contract = [], [], [], []
    for case in cases:
        gold = case.expected["clauses"]
        got = [c.id for c in retrieve(case.input["question"], case.input["contract"], cfg, K)]
        recall.append(sum(g in got for g in gold) / len(gold))
        complete.append(all(g in got for g in gold))
        ranks = [i + 1 for i, cid in enumerate(got) if cid in gold]
        rr.append(1 / ranks[0] if ranks else 0.0)
        wrong_contract.append(sum(not cid.startswith(case.input["contract"] + "-") for cid in got) / K)
    n = len(cases)
    return {
        "recall@3": sum(recall) / n,
        "all gold found": sum(complete) / n,
        "MRR": sum(rr) / n,
        "wrong contract": sum(wrong_contract) / n,
    }


def main() -> None:
    # Questions that need retrieval: skip unanswerable ones and clause lookups.
    cases = [c for c in load_split("dev") if c.expected["clauses"] and "clause_lookup" not in c.tags]
    configs = [("v1/v2 retriever", V1), ("+ contract filter", LexaConfig("f", filter_contract=True)), ("+ synonyms (v3)", V3)]
    print(f"Retrieval on the dev split ({len(cases)} answerable questions, k={K})")
    print(f"  {'retriever':<20} {'recall@3':>8} {'all gold found':>15} {'MRR':>6} {'wrong contract':>15}")
    for label, cfg in configs:
        m = retrieval_metrics(cfg, cases)
        print(f"  {label:<20} {m['recall@3']:>8.2f} {m['all gold found']:>15.2f} {m['MRR']:>6.2f} {m['wrong contract']:>15.2f}")
    for tag in ("single_clause", "multi_clause"):
        subset = [c for c in cases if tag in c.tags]
        print(f"  v3 on {tag} ({len(subset)}): recall@3 {retrieval_metrics(V3, subset)['recall@3']:.2f}")


if __name__ == "__main__":
    main()
