"""A simulated production log for Kvartal, generated with a fixed seed.

There is no production system behind this book, so this module plays the part
of one: users ask questions, one of two retrieval pipelines answers, and the
user does or does not ask a follow-up. The parameters at the top are the
"truth" of the simulated world. The analysis scripts never read them; they see
only the log, as you would in production.

Run from the code/ folder:  python -m ch13.simulate
"""

from __future__ import annotations

import hashlib
import json
import random
from collections import Counter
from pathlib import Path

from ch13.assign import assign

DATA = Path(__file__).parent / "data"
EXPERIMENT = "retrieval-v2"

COMPANIES = ["Nordvik Energi", "Halden Logistics", "Brevik Foods", "Solheim Bank", "Tindra Software", "Astor Pharma"]
NEW_COMPANY = "Kestrel Mining"  # starts reporting mid-month; its filings are not in the index
QUARTERS = ["Q1 2026", "Q2 2026", "Q3 2026"]
METRICS = {"revenue": "million euros", "operating profit": "million euros", "headcount": "employees"}

MULTI_DOC_SHARE = 0.05  # share of real questions that need more than one document

# How each pipeline's answers turn out, by question type: probabilities of
# (good, no_citation, ungrounded, no_answer).
QUALITY = {
    ("control", "single"): (0.86, 0.04, 0.04, 0.06),
    ("treatment", "single"): (0.86, 0.04, 0.04, 0.06),
    ("control", "multi"): (0.50, 0.08, 0.12, 0.30),
    ("treatment", "multi"): (0.66, 0.08, 0.08, 0.18),
    ("any", "unindexed"): (0.00, 0.00, 0.35, 0.65),
}
OUTCOMES = ["good", "no_citation", "ungrounded", "no_answer"]
FOLLOWUP_PROB = {"good": 0.12, "no_citation": 0.20, "ungrounded": 0.45, "no_answer": 0.85}
MEDIAN_LATENCY_MS = {"control": 1800, "treatment": 2520}  # the new pipeline reranks: +40%
MEAN_COST_USD = {"control": 0.0040, "treatment": 0.0052}


def fact(company: str, metric: str, quarter: str) -> int:
    """A stable made-up figure for each (company, metric, quarter)."""
    digest = hashlib.sha256(f"{company}|{metric}|{quarter}".encode()).hexdigest()
    return 120 + int(digest[:6], 16) % 880


def passage(company: str, metric: str, quarter: str) -> str:
    return f"{company} {quarter} report: {metric} was {fact(company, metric, quarter)} {METRICS[metric]}."


def make_question(rng: random.Random, kind: str, company: str,
                  quarters: list[str] = QUARTERS) -> tuple[str, list[str], str]:
    """Returns (question, the passages a perfect retriever would find, a correct answer)."""
    metric = rng.choice(list(METRICS))
    if kind == "multi":
        i, j = sorted(rng.sample(range(len(quarters)), 2))
        q1, q2 = quarters[i], quarters[j]
        a, b = fact(company, metric, q1), fact(company, metric, q2)
        verb = "rose" if b > a else "fell"
        return (
            f"How did {company}'s {metric} change from {q1} to {q2}?",
            [passage(company, metric, q1), passage(company, metric, q2)],
            f"{company}'s {metric} {verb} from {a} to {b} {METRICS[metric]} between {q1} and {q2} [1][2].",
        )
    quarter = rng.choice(quarters)
    return (
        f"What was {company}'s {metric} in {quarter}?",
        [passage(company, metric, quarter)],
        f"{company}'s {metric} in {quarter} was {fact(company, metric, quarter)} {METRICS[metric]} [1].",
    )


def degrade(rng: random.Random, outcome: str, good_answer: str, context: list[str], company: str) -> tuple[str, list[str]]:
    """Turn a correct answer into one of the failure types."""
    if outcome == "no_citation":
        return good_answer.replace(" [1][2]", "").replace(" [1]", ""), context
    if outcome == "no_answer":
        return "I could not find that in the filings.", context[:1] if rng.random() < 0.5 else []
    if outcome == "ungrounded":
        wrong = str(100 + rng.randrange(900))
        numbers = [w for w in good_answer.split() if w.isdigit() and len(w) == 3]
        return good_answer.replace(numbers[-1], wrong), context
    return good_answer, context


def generate(days: int = 14, per_day: int = 600, seed: int = 7, experiment: str | None = EXPERIMENT,
             drift_from_day: int | None = None) -> list[dict]:
    """One dict per question asked. With experiment=None every user gets the control pipeline."""
    rng = random.Random(seed)
    users = [f"u{i:04d}" for i in range(1200)]
    activity = [rng.paretovariate(1.5) for _ in users]  # a few users ask most of the questions
    traces = []
    for day in range(1, days + 1):
        for n in range(per_day):
            user = rng.choices(users, weights=activity)[0]
            variant = assign(user, experiment) if experiment else "control"
            drifted = drift_from_day is not None and day >= drift_from_day and rng.random() < 0.25
            kind = "multi" if rng.random() < MULTI_DOC_SHARE else "single"
            company = NEW_COMPANY if drifted else rng.choice(COMPANIES)
            question, context, good = make_question(rng, kind, company)
            probs = QUALITY[("any", "unindexed")] if drifted else QUALITY[(variant, kind)]
            outcome = rng.choices(OUTCOMES, weights=probs)[0]
            answer, context = degrade(rng, outcome, good, [] if drifted else context, company)
            bad = outcome in ("ungrounded", "no_answer")
            gave_feedback = rng.random() < (0.12 if bad else 0.03)
            thumbs = None
            if gave_feedback:
                thumbs = "down" if rng.random() < (0.9 if bad else 0.1) else "up"
            traces.append({
                "trace_id": f"t{day:02d}-{n:04d}",
                "day": day,
                "user_id": user,
                "variant": variant,
                "question": question,
                "question_type": kind,
                "context": context,
                "answer": answer,
                "latency_ms": round(MEDIAN_LATENCY_MS[variant] * rng.lognormvariate(0, 0.35) * (1.5 if kind == "multi" else 1.0)),
                "cost_usd": round(MEAN_COST_USD[variant] * rng.uniform(0.7, 1.3), 5),
                "followup": rng.random() < FOLLOWUP_PROB[outcome],
                "thumbs": thumbs,
            })
    return traces


def main() -> None:
    log = generate()
    print(f"traces: {len(log)}  users: {len({t['user_id'] for t in log})}  days: {log[-1]['day']}")
    print("by variant:", dict(Counter(t["variant"] for t in log)))
    print("by question type:", dict(Counter(t["question_type"] for t in log)))
    print("with explicit feedback:", sum(t["thumbs"] is not None for t in log))
    sample = log[:12]
    (DATA / "prod_log_sample.jsonl").write_text("".join(json.dumps(t) + "\n" for t in sample))
    print(f"\nfirst trace (12 saved to data/prod_log_sample.jsonl):\n{json.dumps(log[0], indent=2)}")


if __name__ == "__main__":
    main()
