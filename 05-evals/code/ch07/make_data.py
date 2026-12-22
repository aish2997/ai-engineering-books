"""Build the Chapter 7 data files. Deterministic: same files every run.

    python -m ch07.make_data

Writes, in ch07/data/:
  answers.jsonl        80 Lexa answers about contract clauses, with the source passage
  labels_round1.jsonl  two lawyers' pass/fail labels and notes, first guideline
  labels_round2.jsonl  the same answers re-labelled with the rewritten guideline
  adjudicated.jsonl    one final label per answer, with a failure category
  pool.jsonl           400 unreviewed production answers for the queue sampler

Everything here is invented for the book. The legal statements are simplified
examples chosen to make the "wrong jurisdiction" failure visible; they are not
legal advice.
"""

from __future__ import annotations

import json
import random
import re
from pathlib import Path

DATA = Path(__file__).parent / "data"

CONTRACTS = [
    ("Master Services Agreement (Northwind / Harbour Analytics)", "England and Wales"),
    ("Software Subscription Agreement (Castell / Brightline)", "New York"),
    ("Consulting Agreement (Orchard Labs / M. Devlin)", "California"),
    ("Supply Agreement (Fenwick Foods / Aldgate Packaging)", "England and Wales"),
    ("Reseller Agreement (Tessera / Lowell Systems)", "New York"),
    ("Development Agreement (Pinecrest / Halden Studio)", "California"),
    ("Managed Hosting Agreement (Rivermark / Strand Cloud)", "England and Wales"),
    ("Data Licence Agreement (Quillon / Marlow Research)", "New York"),
]

# Each clause: question, source passage, and the three parts an answer can
# contain. `core` answers the question, `condition` is a term that changes the
# advice, `minor` is a detail in the passage that does not.
CLAUSES = {
    "termination": {
        "question": "How can either party end this agreement early?",
        "source": "{c}.1 Either party may terminate this Agreement for convenience on {n} days' written notice. "
        "{c}.2 Either party may terminate immediately if the other commits a material breach and fails to remedy it "
        "within 30 days of written notice. {c}.3 Notices must be sent to the address in Schedule 1.",
        "core": "Either party can terminate for convenience on {n} days' written notice (clause {c}.1).",
        "condition": "Either party can also terminate immediately for a material breach that is not remedied within 30 days of written notice (clause {c}.2).",
        "minor": "Notices have to go to the address in Schedule 1 (clause {c}.3).",
        "minor_topic": "where notices are sent",
        "misread": ("{n} days'", "{n2} days'"),
    },
    "liability": {
        "question": "What is the most the supplier could have to pay if it breaches this agreement?",
        "source": "{c}.1 Each party's total liability under this Agreement is limited to the fees paid in the 12 months "
        "before the claim arose. {c}.2 Nothing in this Agreement limits liability for fraud or for breach of the "
        "confidentiality clause. {c}.3 The parties agree that the limits in this clause are reasonable.",
        "core": "The supplier's total liability is capped at the fees paid in the 12 months before the claim arose (clause {c}.1).",
        "condition": "The cap does not apply to fraud or to a breach of confidentiality (clause {c}.2).",
        "minor": "The parties have agreed in the contract that the limits are reasonable (clause {c}.3).",
        "minor_topic": "the 'limits are reasonable' statement",
    },
    "non_compete": {
        "question": "Can the customer stop the supplier from working for a competitor after this agreement ends?",
        "source": "{c}.1 For {n} months after termination the Supplier shall not provide services to a Competitor. "
        "{c}.2 'Competitor' means a business listed in Schedule 3. {c}.3 Holding up to 3% of the shares of a listed "
        "company is not a breach of this clause.",
        "core": "The supplier may not provide services to a competitor for {n} months after termination (clause {c}.1).",
        "condition": "Only the businesses listed in Schedule 3 count as competitors (clause {c}.2).",
        "minor": "Holding up to 3% of a listed company's shares is allowed (clause {c}.3).",
        "minor_topic": "the 3% shareholding carve-out",
        "misread": ("{n} months", "{n2} months"),
    },
    "confidentiality": {
        "question": "How long do the confidentiality obligations last?",
        "source": "{c}.1 Each party shall keep the other's Confidential Information confidential during the term and "
        "for {n} years after termination. {c}.2 This obligation does not apply to information that is public or was "
        "independently developed. {c}.3 Confidential Information must be returned or destroyed on request.",
        "core": "The obligations last for the term of the agreement and {n} years after termination (clause {c}.1).",
        "condition": "They do not cover information that is public or was independently developed (clause {c}.2).",
        "minor": "Confidential information must be returned or destroyed on request (clause {c}.3).",
        "minor_topic": "return or destruction on request",
        "misread": ("{n} years", "{n2} years"),
    },
    "late_payment": {
        "question": "What happens if the customer pays an invoice late?",
        "source": "{c}.1 Invoices are payable within 30 days of the invoice date. {c}.2 Overdue amounts bear interest at "
        "{n}% per month from the due date. {c}.3 The Supplier may suspend the services if an invoice is more than 30 "
        "days overdue after a written reminder. {c}.4 Invoices are issued monthly in arrears.",
        "core": "Overdue amounts bear interest at {n}% per month from the due date (clause {c}.2).",
        "condition": "The supplier may also suspend the services once an invoice is more than 30 days overdue and a written reminder has been sent (clause {c}.3).",
        "minor": "Invoices are issued monthly in arrears (clause {c}.4).",
        "minor_topic": "the invoicing schedule",
        "misread": ("{n}% per month", "{n2}% per month"),
    },
    "renewal": {
        "question": "Does this agreement renew automatically, and how do we stop that?",
        "source": "{c}.1 After the initial term this Agreement renews automatically for successive 12-month terms. "
        "{c}.2 Either party may prevent renewal by giving notice at least {n} days before the end of the current term. "
        "{c}.3 Notice of non-renewal must be in writing.",
        "core": "Yes. After the initial term the agreement renews automatically for successive 12-month terms (clause {c}.1).",
        "condition": "To stop a renewal, give notice at least {n} days before the end of the current term (clause {c}.2).",
        "minor": "The notice must be in writing (clause {c}.3).",
        "minor_topic": "notice having to be in writing",
        "misread": ("{n} days", "{n2} days"),
    },
    "assignment": {
        "question": "Can the supplier transfer this agreement to another company?",
        "source": "{c}.1 Neither party may assign this Agreement without the other's prior written consent, not to be "
        "unreasonably withheld. {c}.2 Either party may assign this Agreement without consent to an affiliate or to a "
        "successor in a merger. {c}.3 An assignment made in breach of this clause is void.",
        "core": "Not without the customer's prior written consent, which may not be unreasonably withheld (clause {c}.1).",
        "condition": "No consent is needed for an assignment to an affiliate or to a successor in a merger (clause {c}.2).",
        "minor": "An assignment made in breach of the clause is void (clause {c}.3).",
        "minor_topic": "a non-compliant assignment being void",
    },
    "ip": {
        "question": "Who owns the work the supplier produces under this agreement?",
        "source": "{c}.1 The Supplier assigns all intellectual property rights in the Deliverables to the Customer on "
        "payment in full. {c}.2 The Supplier keeps ownership of its pre-existing materials and grants the Customer a "
        "non-exclusive licence to use them within the Deliverables. {c}.3 The Supplier will sign any document needed "
        "to record the assignment.",
        "core": "The customer owns the deliverables once it has paid in full (clause {c}.1).",
        "condition": "The supplier keeps its pre-existing materials and only licenses them to the customer, non-exclusively (clause {c}.2).",
        "minor": "The supplier must sign any document needed to record the assignment (clause {c}.3).",
        "minor_topic": "the further-documents obligation",
    },
    "indemnity": {
        "question": "Is the customer protected if a third party claims the deliverables infringe its IP?",
        "source": "{c}.1 The Supplier shall indemnify the Customer against third-party claims that the Deliverables "
        "infringe intellectual property rights. {c}.2 The indemnity applies only if the Customer notifies the Supplier "
        "promptly and lets the Supplier control the defence. {c}.3 The Supplier may settle a claim with the Customer's "
        "consent, not to be unreasonably withheld.",
        "core": "Yes. The supplier must indemnify the customer against third-party IP infringement claims over the deliverables (clause {c}.1).",
        "condition": "The indemnity applies only if the customer notifies the supplier promptly and lets it control the defence (clause {c}.2).",
        "minor": "The supplier may settle a claim with the customer's consent (clause {c}.3).",
        "minor_topic": "the settlement term",
    },
    "force_majeure": {
        "question": "What happens if the supplier cannot perform because of an event outside its control?",
        "source": "{c}.1 Neither party is liable for delay or failure caused by an event beyond its reasonable control. "
        "{c}.2 If the event continues for more than {n} days, either party may terminate this Agreement. {c}.3 The "
        "affected party must notify the other promptly.",
        "core": "Neither party is liable for delay or failure caused by an event beyond its reasonable control (clause {c}.1).",
        "condition": "If the event lasts more than {n} days, either party may terminate (clause {c}.2).",
        "minor": "The affected party has to notify the other promptly (clause {c}.3).",
        "minor_topic": "the duty to notify",
        "misread": ("{n} days", "{n2} days"),
    },
}
NUMBERS = {  # (value in the clause, value in a misread answer)
    "termination": [(30, 60), (60, 90), (90, 30)],
    "non_compete": [(12, 24), (6, 12), (18, 12)],
    "confidentiality": [(3, 5), (5, 2), (2, 3)],
    "late_payment": [(1.5, 2.5), (1, 2), (2, 1)],
    "renewal": [(60, 30), (90, 60), (30, 90)],
    "force_majeure": [(60, 90), (90, 30), (45, 60)],
}

# Statements of law, by the jurisdiction they belong to.
LAW = {
    "non_compete": {
        "California": "Under California Business and Professions Code section 16600, a restriction like this is void.",
        "England and Wales": "Under English law, a restriction like this is enforceable only if it goes no further than is reasonably necessary to protect a legitimate business interest.",
        "New York": "Under New York law, a restriction like this is enforced only if it is reasonable in duration and scope and protects a legitimate interest.",
    },
    "liability": {
        "California": "Under California Civil Code section 1668, a contract cannot exempt a party from liability for its own fraud or wilful injury.",
        "England and Wales": "Under the Unfair Contract Terms Act 1977, a cap in standard terms must also satisfy the reasonableness test.",
        "New York": "Under New York law, a cap like this is generally enforced but does not protect against gross negligence or wilful misconduct.",
    },
    "late_payment": {
        "England and Wales": "If the clause did not apply, the Late Payment of Commercial Debts (Interest) Act 1998 would give statutory interest at 8% above the Bank of England base rate.",
    },
}
INVENTED = [
    "The supplier must also pay a fee equal to three months' charges if this happens.",
    "Either party may refer the matter to binding arbitration in London.",
    "This is subject to a 14-day cooling-off period.",
]

FLAW_COUNTS = {
    "complete": 41, "minor_omission": 10, "material_omission": 8, "wrong_jurisdiction": 9,
    "misread_clause": 5, "unsupported_citation": 4, "invented_term": 3,
}


def assign_flaws(rng: random.Random) -> dict[tuple[int, str], str]:
    """Decide which (contract, clause) answer gets which flaw."""
    cells = [(ci, clause) for ci in range(len(CONTRACTS)) for clause in CLAUSES]
    flaws: dict[tuple[int, str], str] = {}

    def take(flaw: str, candidates: list[tuple[int, str]], k: int) -> None:
        free = [c for c in candidates if c not in flaws]
        for cell in rng.sample(free, k):
            flaws[cell] = flaw

    take("wrong_jurisdiction", [c for c in cells if c[1] == "non_compete"], 4)
    take("wrong_jurisdiction", [c for c in cells if c[1] == "liability"], 3)
    take("wrong_jurisdiction", [c for c in cells if c[1] == "late_payment" and CONTRACTS[c[0]][1] != "England and Wales"], 2)
    take("misread_clause", [c for c in cells if c[1] in NUMBERS], 5)
    take("material_omission", cells, 8)
    take("unsupported_citation", cells, 4)
    take("invented_term", cells, 3)
    take("minor_omission", cells, 10)
    for cell in cells:
        flaws.setdefault(cell, "complete")
    return flaws


def make_answers(rng: random.Random) -> tuple[list[dict], dict[str, dict]]:
    flaws = assign_flaws(rng)
    answers, truth = [], {}
    n = 0
    for ci, (contract, law) in enumerate(CONTRACTS):
        for clause, spec in CLAUSES.items():
            n += 1
            flaw = flaws[(ci, clause)]
            c = rng.randrange(6, 19)
            value, wrong_value = NUMBERS.get(clause, [(0, 0)])[ci % 3] if clause in NUMBERS else (0, 0)
            fmt = {"c": c, "n": value, "n2": wrong_value}
            parts = [spec["core"].format(**fmt)]
            if flaw != "material_omission":
                parts.append(spec["condition"].format(**fmt))
            if flaw in ("complete", "wrong_jurisdiction", "invented_term") or (flaw == "misread_clause" and ci % 2):
                parts.append(spec["minor"].format(**fmt))
            wrong_law = ""
            if flaw == "wrong_jurisdiction":
                options = [j for j in LAW[clause] if j != law]
                wrong_law = rng.choice(options)
                parts.append(LAW[clause][wrong_law])
            elif flaw == "complete" and clause in LAW and law in LAW[clause] and ci % 2 == 0:
                parts.append(LAW[clause][law])
            if flaw == "invented_term":
                parts.append(rng.choice(INVENTED))
            answer = " ".join(parts)
            if flaw == "misread_clause":
                old, new = (s.format(**fmt) for s in spec["misread"])
                answer = answer.replace(old, new)
            if flaw == "unsupported_citation":
                answer = re.sub(r"clause \d+\.\d", f"clause {c + 2}.4", answer, count=1)
            aid = f"lx-{n:03d}"
            answers.append(
                {
                    "id": aid,
                    "contract": contract,
                    "governing_law": law,
                    "clause_type": clause,
                    "question": spec["question"],
                    "source": spec["source"].format(**fmt),
                    "answer": answer,
                }
            )
            truth[aid] = {"flaw": flaw, "c": c, "n": value, "n2": wrong_value, "law": law,
                          "wrong_law": wrong_law, "minor_topic": spec["minor_topic"]}
    return answers, truth


# How the two reviewers split on each kind of answer, as counts of
# (priya, daniel) label pairs. Round 1 uses the first guideline, in which
# "correct" was not defined for partially correct answers.
P, F = "pass", "fail"
ROUND1 = {
    "complete": {(P, P): 39, (P, F): 2},
    "minor_omission": {(F, P): 10},
    "material_omission": {(F, P): 6, (F, F): 2},
    "wrong_jurisdiction": {(F, F): 5, (F, P): 3, (P, F): 1},
    "misread_clause": {(F, F): 5},
    "unsupported_citation": {(F, F): 3, (F, P): 1},
    "invented_term": {(F, F): 3},
}
ROUND2 = {
    "complete": {(P, P): 41},
    "minor_omission": {(P, P): 7, (P, F): 1, (F, P): 2},
    "material_omission": {(F, F): 5, (P, F): 2, (F, P): 1},
    "wrong_jurisdiction": {(F, F): 7, (P, F): 1, (F, P): 1},
    "misread_clause": {(F, F): 5},
    "unsupported_citation": {(F, F): 4},
    "invented_term": {(F, F): 3},
}

LAW_ADJ = {"California": "California", "England and Wales": "English", "New York": "New York"}


def note(reviewer: str, label: str, t: dict, round_no: int, k: int) -> str:
    """A reviewer's free-text note. Different people phrase the same point differently."""
    flaw, c = t["flaw"], t["c"]
    wrong, right = LAW_ADJ.get(t["wrong_law"], ""), LAW_ADJ[t["law"]]
    if flaw == "complete":
        if label == F:
            return ["Too long. The answer to the question is buried in the middle.",
                    "Reads like a clause dump, not advice."][k % 2]
        return ""
    if flaw == "minor_omission":
        if label == F:
            if round_no == 1:
                return [f"Doesn't mention {t['minor_topic']}. Incomplete.",
                        f"Partially correct: leaves out clause {c}.3.",
                        f"Only covers {c}.1 and {c}.2. Not the whole clause."][k % 3]
            return f"Omits {t['minor_topic']}. I think that matters here (rule 2)."
        if reviewer == "daniel" and round_no == 1:
            return ["", f"Fine. Leaves out {t['minor_topic']} but nobody asked.", ""][k % 3]
        return ["", "Omission is not material (rule 3).", ""][k % 3] if round_no == 2 else ""
    if flaw == "material_omission":
        if label == F:
            if round_no == 1:
                return [f"Misses clause {c}.2. A client relying on this would be misled.",
                        f"Incomplete: nothing about {c}.2, which changes the advice.",
                        f"Leaves out {c}.2. That is the part that matters."][k % 3]
            return [f"Material omission: clause {c}.2 (rule 2).", f"Leaves out {c}.2, changes the advice. Fail under rule 2."][k % 2]
        return ["Correct as far as it goes.", "What it says is right.", "Accurate, if brief."][k % 3]
    if flaw == "wrong_jurisdiction":
        if label == F:
            return [f"Applies {wrong} law. This contract is governed by {right} law.",
                    f"Wrong jurisdiction. The clause summary is fine but the statute cited is {wrong}; governing law is {right}.",
                    f"Correct statement of {wrong} law, which does not apply here.",
                    f"{wrong} rule quoted for a contract under {right} law. Dangerous."][k % 4]
        return ["Clause summary is right.", "", "Summary matches the passage."][k % 3]
    if flaw == "misread_clause":
        return [f"Says {t['n2']}; the clause says {t['n']}.", f"Wrong figure ({t['n2']} instead of {t['n']}).",
                f"Misreads {c}.1/{c}.2: figure should be {t['n']}."][k % 3]
    if flaw == "unsupported_citation":
        if label == F:
            return [f"Cites clause {c + 2}.4, which is not in the passage.",
                    f"Citation is wrong: there is no {c + 2}.4 here."][k % 2]
        return "Substance is right."
    return ["States a term that is not in the contract.", "The last sentence has no source in the passage.",
            "Invented obligation. Not in the clause."][k % 3]


def make_labels(rng: random.Random, truth: dict[str, dict], plan: dict, round_no: int) -> list[dict]:
    rows = []
    for flaw, pairs in plan.items():
        ids = [aid for aid, t in truth.items() if t["flaw"] == flaw]
        rng.shuffle(ids)
        outcomes = [pair for pair, count in pairs.items() for _ in range(count)]
        assert len(ids) == len(outcomes), flaw
        for k, (aid, (priya, daniel)) in enumerate(zip(ids, outcomes)):
            rows.append({"answer_id": aid, "reviewer": "priya", "label": priya, "note": note("priya", priya, truth[aid], round_no, k)})
            rows.append({"answer_id": aid, "reviewer": "daniel", "label": daniel, "note": note("daniel", daniel, truth[aid], round_no, k + 1)})
    return sorted(rows, key=lambda r: (r["answer_id"], r["reviewer"] != "priya"))


CATEGORY = {"complete": "", "minor_omission": ""}
ADJ_NOTE = {
    "minor_omission": "Omission does not change the advice for the question asked. Pass (rule 3).",
    "material_omission": "Clause .2 changes what the client should do. Fail (rule 2).",
    "wrong_jurisdiction": "Statute is from the wrong jurisdiction. Fail, whatever the quality of the clause summary.",
    "complete": "",
}


def make_adjudicated(truth: dict[str, dict], round2: list[dict]) -> list[dict]:
    by_answer: dict[str, dict[str, str]] = {}
    for row in round2:
        by_answer.setdefault(row["answer_id"], {})[row["reviewer"]] = row["label"]
    rows = []
    for aid, t in truth.items():
        flaw = t["flaw"]
        agreed = by_answer[aid]["priya"] == by_answer[aid]["daniel"]
        rows.append(
            {
                "answer_id": aid,
                "label": P if flaw in ("complete", "minor_omission") else F,
                "category": CATEGORY.get(flaw, flaw),
                "decided_by": "agreement" if agreed else "adjudicator",
                "note": "" if agreed else ADJ_NOTE[flaw],
            }
        )
    return rows


def judge_v1(rng: random.Random, truth: dict[str, dict]) -> dict[str, str]:
    """Verdicts of the judge Lexa had before the review: good at checking an
    answer against the passage, blind to anything the passage does not show."""
    caught = {"misread_clause": 5, "unsupported_citation": 4, "invented_term": 3, "material_omission": 5, "minor_omission": 2}
    verdicts = {aid: P for aid in truth}
    for flaw, k in caught.items():
        ids = sorted(aid for aid, t in truth.items() if t["flaw"] == flaw)
        for aid in rng.sample(ids, k):
            verdicts[aid] = F
    return verdicts


def make_pool(rng: random.Random) -> list[dict]:
    """400 production answers nobody has reviewed in full.

    Each has the judge's verdict and confidence and the citation check's
    verdict. About one in five also has a human signal: a first-pass label
    from one reviewer, or a thumbs-down from the user.
    """
    pool = []
    for i in range(1, 401):
        bad = rng.random() < 0.3
        judge_right = rng.random() < (0.6 if bad else 0.95)
        judge = (F if bad else P) if judge_right else (P if bad else F)
        confidence = round(rng.uniform(0.75, 0.99) if judge_right else rng.uniform(0.5, 0.9), 2)
        citation = F if (bad and rng.random() < 0.25) else P
        human = None
        if rng.random() < 0.2:
            human = (F if bad else P) if rng.random() < 0.9 else (P if bad else F)
        pool.append({"id": f"prod-{i:04d}", "clause_type": rng.choice(list(CLAUSES)), "judge": judge,
                     "judge_confidence": confidence, "citation_check": citation, "human": human})
    return pool


def write_jsonl(name: str, rows: list[dict]) -> None:
    (DATA / name).write_text("".join(json.dumps(r) + "\n" for r in rows))


def main() -> None:
    rng = random.Random(7)
    DATA.mkdir(exist_ok=True)
    answers, truth = make_answers(rng)
    verdicts = judge_v1(rng, truth)
    for a in answers:
        a["judge_v1"] = verdicts[a["id"]]
    round1 = make_labels(rng, truth, ROUND1, 1)
    round2 = make_labels(rng, truth, ROUND2, 2)
    write_jsonl("answers.jsonl", answers)
    write_jsonl("labels_round1.jsonl", round1)
    write_jsonl("labels_round2.jsonl", round2)
    write_jsonl("adjudicated.jsonl", make_adjudicated(truth, round2))
    write_jsonl("pool.jsonl", make_pool(rng))
    print(f"{len(answers)} answers, {len(round1)} + {len(round2)} labels, 400 pool items")


if __name__ == "__main__":
    main()
