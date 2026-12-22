"""What the scripted model says. This file is the 'model' when you run offline.

For each question there are three kinds of reply, matching the three prompts
in lexa.py: naive, grounded (answer only from the contract) and quoted (JSON
with quotes first). The quoted replies are a list: first attempt, then the
reply after the code sends a verification error back.

The flaws are deliberate and typical: a plausible invented clause, a number
swapped for another number in the same document, a quote tidied up instead of
copied, an answer that says more than its quote, and one refusal to answer a
question the contract does cover.
"""

from __future__ import annotations

import json

NOT_FOUND = json.dumps({"found": False, "quotes": [], "answer": ""})


def q(answer: str, *quotes: tuple[str, str]) -> str:
    return json.dumps({"found": True, "quotes": [{"clause": c, "text": t} for c, t in quotes], "answer": answer})


SCRIPT: dict[str, dict] = {
    "Q01": {
        "naive": "The initial term is 36 months from 1 March 2026 (clause 2.1).",
        "quoted": [q("The initial term is 36 months, starting on 1 March 2026.",
                     ("2.1", "This Agreement starts on 1 March 2026 and continues for an initial term of thirty-six (36) months."))],
    },
    "Q02": {
        "naive": "The Customer must pay each invoice within 30 days of the invoice date (clause 5.2).",
        "quoted": [
            q("The Customer must pay each undisputed invoice within 30 days of the invoice date.",
              ("5.2", "The Customer shall pay each undisputed invoice within forty-five (45) days of the invoice date.")),
            q("The Customer must pay each undisputed invoice within 45 days of the invoice date.",
              ("5.2", "The Customer shall pay each undisputed invoice within forty-five (45) days of the invoice date.")),
        ],
    },
    "Q03": {
        "naive": "Each party's total liability in a contract year is capped at 100% of the Fees for that year (clause 9.2).",
        "quoted": [q("Each party's total liability in a contract year is capped at 100% of the Fees paid or payable in that year. Liability for death, personal injury caused by negligence, and fraud is not capped.",
                     ("9.2", "each party's total liability under this Agreement in any contract year is limited to 100% of the Fees paid or payable in that contract year"),
                     ("9.1", "Neither party excludes liability for death or personal injury caused by negligence, or for fraud."))],
    },
    "Q04": {
        "naive": "Yes. Either party may terminate for convenience by giving at least 60 days' written notice (clause 10.1).",
        "quoted": [q("Yes. Either party may terminate for convenience by giving at least 60 days' written notice.",
                     ("10.1", "may terminate this Agreement for convenience by giving at least sixty (60) days' written notice"))],
    },
    "Q05": {
        "naive": "The agreement is governed by the laws of England and Wales (clause 12.2).",
        "quoted": [q("The laws of England and Wales.",
                     ("12.2", "This Agreement is governed by the laws of England and Wales."))],
    },
    "Q06": {
        "naive": "The confidentiality obligations continue for 5 years after termination or expiry (clause 6.2).",
        "quoted": [
            q("They continue for 5 years after the agreement terminates or expires.",
              ("6.2", "The confidentiality obligations continue for five (5) years after termination or expiry.")),
            q("They continue for 5 years after the agreement terminates or expires.",
              ("6.2", "The obligations in this clause 6 continue for five (5) years after termination or expiry of this Agreement.")),
        ],
    },
    "Q07": {
        "naive": "The Supplier must make the Services available at least 99.5% of the time in each calendar month (clause 4.1).",
        "quoted": [q("The Supplier must make the Services available at least 99.5% of the time in each calendar month.",
                     ("4.1", "The Supplier shall make the Services available at least 99.5% of the time in each calendar month"))],
    },
    "Q08": {
        "naive": "The Customer gets a credit of 5% of the monthly Fees for each full 0.5% below 99.5%, up to 25% (clause 4.2).",
        "quoted": [q("A credit of 5% of the monthly Fees for each full 0.5% that availability falls below 99.5%, capped at 25% of the monthly Fees.",
                     ("4.2", "the Customer is entitled to a service credit of 5% of the monthly Fees for each full 0.5% below that level, up to a maximum of 25% of the monthly Fees"),
                     ("4.2", "If availability in a calendar month falls below 99.5%"))],
    },
    "Q09": {
        "naive": "The Supplier keeps Customer Data available for export for 30 days, then deletes it within 60 days (clauses 11.1 and 11.2).",
        # The contract answers this under "Exit", but the model looks for the
        # word "return" and gives up: the cost of permission to abstain.
        "grounded": "NOT IN CONTRACT",
        "quoted": [NOT_FOUND],
    },
    "Q10": {
        "naive": "Either party can stop the renewal by giving written notice at least 90 days before the end of the current term (clause 2.2).",
        "quoted": [q("Written notice of non-renewal at least 90 days before the end of the current term.",
                     ("2.2", "unless either party gives written notice of non-renewal at least ninety (90) days before the end of the then-current term"))],
    },
    "Q11": {
        "naive": "Yes. Under clause 12.5 the Customer may not solicit or hire the Supplier's employees for 12 months after termination.",
        "grounded": "NOT IN CONTRACT",
        "quoted": [NOT_FOUND],
    },
    "Q12": {
        "naive": "The Supplier must notify the Customer of a personal data breach within 72 hours of becoming aware of it (clause 8.2).",
        "grounded": "The Supplier must notify the Customer of a personal data breach within 72 hours of becoming aware of it (clause 8.2).",
        "quoted": [
            q("The Supplier must report a personal data breach within 72 hours.",
              ("8.2", "The Supplier shall notify the Customer of any personal data breach within seventy-two (72) hours.")),
            NOT_FOUND,
        ],
    },
    "Q13": {
        "naive": "Under clause 9.4 the Supplier must maintain professional indemnity insurance of at least USD 2,000,000.",
        "grounded": "NOT IN CONTRACT",
        "quoted": [NOT_FOUND],
    },
    "Q14": {
        "naive": "The Supplier may increase the Fees once a year by no more than 5% (clause 5.4).",
        "grounded": "The Supplier may increase the Fees once a year by no more than 5% (clause 5.4).",
        "quoted": [
            q("The Supplier may increase the Fees once a year by no more than 5%.",
              ("5.4", "The Supplier may increase the Fees once in each contract year by no more than 5%.")),
            q("The Supplier may increase the Fees once a year by no more than 5%.",
              ("5.1", "The Supplier may increase the Fees once in each contract year by no more than 5%.")),
        ],
    },
    "Q15": {
        "naive": "The contract does not address source code escrow.",
        "grounded": "NOT IN CONTRACT",
        "quoted": [NOT_FOUND],
    },
}

# The second-pass verifier is also scripted. It objects to two answers.
VERIFIER: dict[str, dict] = {
    "Q04": {"supported": False, "reason": "The quoted clause gives this right to the Customer. Nothing quoted gives it to the Supplier."},
    "Q07": {"supported": False, "reason": "The quoted clause excludes scheduled maintenance, which the answer leaves out."},
}
