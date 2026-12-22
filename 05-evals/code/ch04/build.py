"""Build Helpline's version 2 dataset: 25 hand-written cases grow to 200.

    hand-written cases
  + synthetic candidates that passed human review
  + scrubbed, deduplicated cases sampled from the support log
  = data/helpline_v2.jsonl

    python -m ch04.build
"""

from __future__ import annotations

import hashlib
import json
import random
from collections import Counter
from pathlib import Path

from evalkit import Case, load_cases, save_cases

from .coverage import coverage_report, crosstab, dedupe, similarity
from .helpline import make_case
from .scrub import needs_review, scrub

DATA = Path(__file__).parent / "data"
TARGET = 200


def reviewed_synthetic() -> tuple[list[Case], Counter]:
    """Synthetic candidates minus the ones the human reviewer rejected."""
    review = [json.loads(line) for line in (DATA / "synthetic_review.jsonl").read_text().splitlines()]
    rejected = {r["id"]: r["reason"] for r in review if r["decision"] == "reject"}
    candidates = load_cases(DATA / "synthetic_candidates.jsonl")
    return [c for c in candidates if c.id not in rejected], Counter(rejected.values())


def case_from_ticket(ticket: dict) -> Case:
    text, _ = scrub(ticket["message"])
    intents = ticket["categories"]
    tags = ["multi_intent"] if len(intents) > 1 else []
    return make_case("log-" + ticket["ticket_id"][2:], text, intents, tags, "logs", received=ticket["received"])


def sample_logs(existing: list[Case], needed: int, seed: int = 21) -> tuple[list[Case], Counter]:
    """Walk the log in random order, keeping tickets that add something new."""
    tickets = [json.loads(line) for line in (DATA / "support_logs.jsonl").read_text().splitlines()]
    random.Random(seed).shuffle(tickets)
    kept: list[Case] = []
    stats: Counter = Counter()
    for ticket in tickets:
        if len(kept) == needed:
            break
        stats["read"] += 1
        case = case_from_ticket(ticket)
        if needs_review(case.input):
            stats["held for PII review"] += 1
        elif any(similarity(case.input, other.input) >= 0.8 for other in existing + kept):
            stats["near-duplicate"] += 1
        else:
            kept.append(case)
    return kept, stats


def fingerprint(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:12]


if __name__ == "__main__":
    v1 = load_cases(DATA / "helpline_v1.jsonl")
    synthetic, rejected = reviewed_synthetic()
    print(f"synthetic: {len(synthetic) + sum(rejected.values())} candidates, {sum(rejected.values())} rejected in review {dict(rejected)}")

    base, dropped = dedupe(v1 + synthetic)
    print(f"hand-written + synthetic: {len(base)} after removing {len(dropped)} near-duplicates")

    from_logs, stats = sample_logs(base, TARGET - len(base))
    print(f"logs: {dict(stats)}, kept {len(from_logs)}\n")

    v2 = base + from_logs
    out = DATA / "helpline_v2.jsonl"
    save_cases(v2, out)

    coverage_report(v1, "v1")
    crosstab(v1)
    print()
    coverage_report(v2, "v2")
    crosstab(v2)

    manifest = {
        "name": "helpline",
        "version": 2,
        "cases": len(v2),
        "sha256": fingerprint(out),
        "sources": dict(Counter(c.metadata["source"] for c in v2)),
        "changes": "Added scrubbed support-log sample (Oct 2026) and reviewed synthetic cases; new tags multi_intent, vague.",
    }
    (DATA / "helpline_v2.manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"\nwrote {out.name} ({manifest['cases']} cases, sha256 {manifest['sha256']})")
