"""Exercise 3: score unlabelled production questions with reference-free checks only.

    python -m ch16.solutions.ex3_online_sample
"""

from evalkit import Case

from ..lexa import VERSIONS, Lexa
from ..scorers import citation_exists, format_ok, is_refusal, quote_in_source

# No expected answers: this is what production traffic looks like.
TRAFFIC = [
    ("MSA", "When do invoices fall due?"),
    ("MSA", "What happens to our data when the contract ends?"),
    ("MSA", "How much notice for a price rise?"),
    ("MSA", "Is the supplier liable for lost profits?"),
    ("MSA", "Who owns the intellectual property in the deliverables?"),
    ("NDA", "Can we get an injunction if they leak our information?"),
    ("NDA", "What counts as confidential information?"),
    ("LEASE", "Can we sublet one of the meeting rooms?"),
    ("LEASE", "When is the rent reviewed?"),
    ("LEASE", "Who pays for the building insurance?"),
]
ONLINE_SCORERS = [format_ok, citation_exists, quote_in_source]  # none of these reads case.expected

if __name__ == "__main__":
    for version in ("v1", "v4"):
        lexa = Lexa(VERSIONS[version])
        flagged, refused = [], 0
        for i, (contract, question) in enumerate(TRAFFIC):
            case = Case(f"prod-{i:02d}", {"contract": contract, "question": question})
            out = lexa(case.input)
            refused += is_refusal(out["text"])
            failed = [s for s in (scorer(case, out) for scorer in ONLINE_SCORERS) if not s.passed]
            if failed:
                flagged.append((case.id, question, failed[0]))
        print(f"lexa-{version}: {len(TRAFFIC)} sampled answers, {len(flagged)} flagged by code checks, {refused} refusals")
        for cid, question, score in flagged:
            print(f"  {cid} {question!r}: {score.name}: {score.reason}")
    print("Refusals and a random sample of unflagged answers go to the lawyers' review queue;")
    print("whatever they reject becomes a new dataset case.")
