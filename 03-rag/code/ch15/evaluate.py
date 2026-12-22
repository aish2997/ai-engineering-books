"""Measure the capstone against the chapter 7 baseline.

Run from the code/ folder:  python -m ch15.evaluate

Part 1 answers the 48 shared questions with the baseline and then with the
capstone, switching one stage on at a time. Parts 2 to 5 use the extra
question sets in ch15/data/.
"""

from __future__ import annotations

import json
from dataclasses import replace
from typing import Any

from common import get_model
from ragkit import BM25Index, answer, chunk_corpus, load_corpus, load_questions, reader_model, recall_at_k, terms

from .ingest import DATA, build_store
from .pipeline import BASELINE, FULL, Config, Final, Kvartal
from .tenancy import Caller

ANALYST = Caller("maja", "fjord-capital")
KINDS = ["event", "figure", "paraphrase"]


def load(name: str) -> list[dict[str, Any]]:
    return [json.loads(line) for line in (DATA / name).read_text().splitlines() if line.strip()]


def _norm(text: str) -> str:
    return " ".join(terms(text))


def has_answer(expected: str, text: str) -> bool:
    """Every comma-separated part of the expected answer appears in the text."""
    return all(_norm(part) in _norm(text) for part in expected.split(","))


def grade(expected: str | None, final: Final) -> str:
    """right, wrong (answered incorrectly), abstained (correctly) or missed (abstained on an answerable question)."""
    if final.status == "abstained":
        return "abstained" if expected is None else "missed"
    return "right" if expected is not None and has_answer(expected, final.text) else "wrong"


def shared_baseline(question: str) -> Final:
    """Chapter 7 exactly: the shared BM25 index over the 20 reports, top 5, the shared reader."""
    hits = _BM25.search(question, k=5)
    text = answer(_READER, question, hits).text
    return Final("abstained" if text.startswith("I don't know") else "answered", text, hits=hits)


_BM25 = BM25Index(chunk_corpus(load_corpus()))
_READER = get_model(reader_model())

_RETRIEVAL = dict(hybrid=True, rerank=True, filters=True)
STAGES: list[tuple[str, Config | None]] = [
    ("baseline (chapter 7)", None),
    ("capstone, stages off", BASELINE),
    ("+ hybrid, RRF", Config(hybrid=True)),
    ("+ rerank", Config(hybrid=True, rerank=True)),
    ("+ filters", Config(**_RETRIEVAL)),
    ("+ verify and judge", Config(**_RETRIEVAL, verify=True)),
    ("+ retry once", Config(**_RETRIEVAL, verify=True, retries=1)),
    ("+ rewrite", Config(**_RETRIEVAL, verify=True, retries=1, rewrite=True)),
    ("+ SQL route (full)", FULL),
]
LEAVE_ONE_OUT = [
    ("full", FULL),
    ("full without hybrid", replace(FULL, hybrid=False)),
    ("full without rerank", replace(FULL, rerank=False)),
    ("full without filters", replace(FULL, filters=False)),
    ("full without verify", replace(FULL, verify=False)),
]


def run_shared(config: Config | None, store) -> dict[str, Any]:
    system = Kvartal(store, config) if config else None
    row: dict[str, Any] = {k: 0 for k in KINDS} | {"recall": 0.0, "wrong": 0, "missed": 0, "abstained": 0, "ms": 0.0, "usd": 0.0}
    row["failures"] = []
    for q in load_questions():
        final = system.ask(ANALYST, q["question"]) if system else shared_baseline(q["question"])
        outcome = grade(q["answer"], final)
        if outcome == "right":
            row[q["kind"]] += 1
        elif outcome != "abstained":
            row[outcome] += 1
            row["failures"].append((q["id"], outcome, final.reason or final.text[:70]))
        else:
            row["abstained"] += 1
        if q["doc_id"]:
            row["recall"] += recall_at_k(final.hits, q) / 45
        if final.record:
            row["ms"] += final.record.ms / 48
            row["usd"] += final.record.usd / 48
    return row


HEADER = (f"{'configuration':<22} {'recall@5':>8} {'event':>6} {'figure':>6} {'paraphr':>7} {'right':>6} {'wrong':>6} "
          f"{'missed':>6} {'abstain':>7} {'ms':>6} {'usd':>8}")


def show(label: str, row: dict[str, Any], costed: bool = True) -> None:
    right = sum(row[k] for k in KINDS)
    cost = f"{row['ms']:>6.0f} {row['usd']:>8.5f}" if costed else f"{'-':>6} {'-':>8}"
    print(f"{label:<22} {row['recall']:>8.2f} {row['event']:>6} {row['figure']:>6} {row['paraphrase']:>7} "
          f"{right:>3}/45 {row['wrong']:>6} {row['missed']:>6} {row['abstained']:>5}/3 {cost}")


def part1(store) -> None:
    print("Part 1. The 48 shared questions (20 event, 10 figure, 15 paraphrase, 3 unanswerable)")
    print("right = correct answer; wrong = answered incorrectly; missed = abstained on an answerable question;")
    print("abstain = unanswerable questions that ended as abstentions\n")
    print(HEADER)
    for label, config in STAGES:
        row = run_shared(config, store)
        show(label, row, costed=config is not None)
    print("\nWhat the full system still gets wrong on the 48:")
    for qid, outcome, why in row["failures"]:
        print(f"  {qid:<20} {outcome:<7} {why}")
    print("\nLeave one stage out of the full system:")
    print(HEADER)
    for label, config in LEAVE_ONE_OUT:
        show(label, run_shared(config, store))


def part2(store) -> None:
    print("\nPart 2. Follow-up questions (7 follow-up turns in 4 conversations)")
    for label, config in [("stages off", BASELINE), ("full", FULL), ("full, no rewrite", replace(FULL, rewrite=False))]:
        system, tally = Kvartal(store, config), {"right": 0, "wrong": 0, "missed": 0, "abstained": 0}
        notes = []
        for conv in load("followups.jsonl"):
            history: list[str] = []
            for n, turn in enumerate(conv["turns"]):
                final = system.ask(ANALYST, turn["q"], history)
                history.append(final.standalone)
                if n:
                    outcome = grade(turn["answer"], final)
                    tally[outcome] += 1
                    if config == FULL:
                        notes.append(f"    {conv['id']}.{n + 1} {outcome:<9} {turn['q']!r} -> {final.standalone!r}")
        print(f"  {label:<17} right {tally['right']}  wrong {tally['wrong']}  missed {tally['missed']}  "
              f"correctly abstained {tally['abstained']}")
        print("\n".join(notes)) if notes else None


def part3(store) -> None:
    print("\nPart 3. Computed questions (6 answerable from the table, 2 that must be refused)")
    for label, config in [("stages off", BASELINE), ("full", FULL)]:
        system, tally, notes = Kvartal(store, config), {"right": 0, "wrong": 0, "missed": 0, "abstained": 0}, []
        for q in load("computed.jsonl"):
            final = system.ask(ANALYST, q["question"])
            outcome = grade(q["answer"], final)
            tally[outcome] += 1
            notes.append(f"    {q['id']} {outcome:<9} {final.reason or final.text[:74]}")
        print(f"  {label:<17} right {tally['right']}  wrong {tally['wrong']}  missed {tally['missed']}  "
              f"correctly abstained {tally['abstained']}")
        print("\n".join(notes))


def part4(store) -> None:
    print("\nPart 4. Cross-tenant questions (4 the caller may have answered, 4 it may not)")
    leaky = BM25Index(list(store.chunks.values()))  # the code path with no tenant filter
    system, wrong = Kvartal(store, FULL), []
    for label in ("search without a tenant filter", "full"):
        tally, leaks = {"right": 0, "wrong": 0, "missed": 0, "abstained": 0}, 0
        for q in load("cross_tenant.jsonl"):
            caller = Caller("test", q["tenant"])
            if label == "full":
                final = system.ask(caller, q["question"])
            else:
                hits = leaky.search(q["question"], k=5)
                text = answer(_READER, q["question"], hits).text
                final = Final("abstained" if text.startswith("I don't know") else "answered", text, hits=hits)
            outcome = grade(q["answer"], final)
            tally[outcome] += 1
            leaks += any(h.chunk.meta["tenant"] not in ("public", q["tenant"]) for h in final.hits)
            if label == "full" and outcome == "wrong":
                wrong.append(f"    {q['id']} wrong, from a public report: {final.text[:80]}")
        print(f"  {label:<31} right {tally['right']}  wrong {tally['wrong']}  missed {tally['missed']}  "
              f"correctly abstained {tally['abstained']}  questions with another tenant's chunk in the prompt: {leaks}")
    print("\n".join(wrong))


def part5(store) -> None:
    print("\nPart 5. Six more unanswerable questions the judge was not written against")
    system = Kvartal(store, FULL)
    for q in load("unanswerable_extra.jsonl"):
        final = system.ask(ANALYST, q["question"])
        print(f"  {q['id']} {final.status:<9} {q['question']:<56} {final.reason or final.text[:60]}")


def main() -> None:
    store = build_store()
    print(f"index: {len(store.docs)} documents, {len(store.chunks)} chunks "
          f"({sum(1 for c in store.chunks.values() if c.meta['tenant'] != 'public')} private)\n")
    part1(store)
    part2(store)
    part3(store)
    part4(store)
    part5(store)


if __name__ == "__main__":
    main()
