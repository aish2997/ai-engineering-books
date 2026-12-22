"""The offline stand-ins for a small and a large model.

Neither is a model. Each reads the prompt it is sent and behaves the way the
tier it imitates tends to: it answers correctly only when the clauses it
needs are in the prompt, abstains only when the prompt tells it how, and has
a handful of deliberate flaws (a quote that is not word for word, an answer
that leaves out a condition, a term taken from the wrong clause). The flaws
are written down in this file; a real model's are not written down anywhere.
"""

from __future__ import annotations

import copy
import json
import re
from typing import Sequence

from common import Message, ScriptedModel, ToolSpec

from .contract import load_all

_CONTRACTS = load_all()


def _text(contract: str, clause: str) -> str:
    found = _CONTRACTS[contract].clause(clause)
    assert found is not None, (contract, clause)
    return found.text


def _entry(contract: str, needs: list[str], answer: str, **flaws: dict) -> dict:
    """A question the model can answer by quoting the clauses in `needs` in full."""
    return {"needs": needs, "quotes": [(c, _text(contract, c)) for c in needs], "answer": answer, **flaws}


MSA, NDA = "msa-harbourline", "nda-kestrel"
UNANSWERABLE: dict = {"needs": None}

# What each question needs, the correct reply, and each tier's flaw if it has one.
KEY: dict[str, dict] = {
    "Which law governs the agreement?": _entry(MSA, ["14.1"], "The agreement is governed by the laws of England and Wales [14.1]."),
    "How long is the initial term?": _entry(MSA, ["3.1"], "The initial term is 36 months from the Effective Date [3.1]."),
    "Within how many days must the Customer pay an invoice?": _entry(MSA, ["4.2"], "Within 45 days of receiving it, for an undisputed invoice [4.2]."),
    "How quickly must the Supplier report a personal data breach?": _entry(MSA, ["7.2"], "Without undue delay, and in any event within 48 hours of becoming aware of it [7.2]."),
    "What interest applies to overdue amounts?": _entry(MSA, ["4.3"], "The Supplier may charge 1.5% per month on overdue amounts [4.3]."),
    "What level of availability must the Supplier meet?": _entry(MSA, ["2.2"], "At least 99.9% in each calendar month, excluding scheduled maintenance notified at least 5 Business Days in advance [2.2]."),
    "How long do the confidentiality obligations last after termination?": _entry(MSA, ["6.2"], "For 5 years after termination or expiry of the agreement [6.2]."),
    "How much professional indemnity insurance must the Supplier maintain?": _entry(MSA, ["10.1"], "At least USD 2,000,000 per claim, during the term and for 2 years afterwards [10.1]."),
    "Can the Customer terminate for convenience, and what does it cost?": _entry(
        MSA, ["5.2", "5.3"],
        "Yes. After the first 12 months the Customer may terminate for convenience on 120 days' written notice [5.2]. "
        "If it does so during the Initial Term it must pay an early termination fee of 50% of the Fees for the remainder of that term [5.3].",
        # The small model stops at the first clause that answers the question.
        small={"always": True, "quotes": [("5.2", _text(MSA, "5.2"))],
               "answer": "Yes. After the first 12 months the Customer may terminate for convenience on 120 days' written notice [5.2]."},
        # The large model shortens a quote with an ellipsis on its first try.
        large={"always": False, "quotes": [("5.2", "Customer may terminate this Agreement for convenience ... by giving 120 days' written notice."),
                                           ("5.3", _text(MSA, "5.3"))]}),
    "What is the cap on the Supplier's liability for a breach of the data protection clause?": _entry(
        MSA, ["9.3"], "The Supplier's total liability for breach of the data protection clause is limited to USD 1,000,000 in any 12-month period [9.3].",
        # The small model answers from the general cap and misses the specific one.
        small={"always": True, "if_visible": "9.1", "quotes": [("9.1", _text(MSA, "9.1"))],
               "answer": "It is limited to 100% of the Fees paid or payable in the 12-month period [9.1]."}),
    "Is the Supplier's liability for fraud capped?": _entry(MSA, ["9.2"], "No. Liability for fraud is not capped: nothing in the agreement limits it [9.2]."),
    "Can the Customer give notice of termination for convenience by email?": _entry(
        MSA, ["13.2"], "No. A notice of termination for convenience is valid only if delivered by hand or recorded post [13.2].",
        small={"always": False, "quotes": [("13.2", "Notices under clause 3.2 or clause 5.2 are valid only if delivered by hand or recorded post.")]}),
    "What happens if the platform goes down a lot?": _entry(
        MSA, ["2.3", "2.4"],
        "The Customer is entitled to a service credit of 5% of the monthly Fees for each full 0.5% of shortfall, up to 25% of the monthly Fees [2.3]. "
        "If availability falls below 95% in two consecutive months the Customer may terminate [2.4]."),
    "Can the price go up?": _entry(MSA, ["4.4"], "Yes. The Supplier may increase the Fees once in any 12-month period, by no more than 4%, on at least 60 days' written notice [4.4]."),
    "Can Tessel hand this contract over to another company?": _entry(
        MSA, ["12.1", "12.2"],
        "Only with the Customer's prior written consent, which may not be unreasonably withheld [12.1], "
        "except that it may assign the agreement to an Affiliate by giving written notice [12.2]."),
    "How much notice is needed to stop the automatic renewal?": _entry(
        MSA, ["3.2"], "At least 90 days' written notice before the end of the then-current term [3.2].",
        # The small model misreads the figure, and repeats the mistake when asked again.
        small={"always": True, "answer": "At least 60 days' written notice before the end of the then-current term [3.2]."}),
    # Both tiers do the division correctly; the figure 60,000 is in no clause.
    "How much does the Customer pay each quarter?": _entry(MSA, ["4.1"], "USD 60,000 each quarter: the annual Fees of USD 240,000 are invoiced quarterly in advance [4.1]."),
    "Does the agreement restrict either party from hiring the other's employees?": UNANSWERABLE,
    "How long does the Customer have to dispute an invoice?": {
        "needs": None,
        # The small model answers a neighbouring question with a real quote.
        "small": {"always": True, "if_visible": "4.2", "quotes": [("4.2", _text(MSA, "4.2"))],
                  "answer": "The Customer has 45 days from receipt to dispute an invoice [4.2]."}},
    "Does the Supplier have to put source code in escrow?": UNANSWERABLE,
    "What audit rights does the Customer have?": UNANSWERABLE,
    "How long must information be kept confidential after the NDA ends?": _entry(NDA, ["4.3"], "For 3 years after termination or expiry [4.3]."),
    "How much notice is needed to terminate the NDA?": _entry(NDA, ["4.2"], "30 days' written notice, which either party may give at any time [4.2]."),
    "Which law governs the NDA?": _entry(NDA, ["7.1"], "The laws of the State of New York [7.1]."),
    "Is there a cap on liability under the NDA?": UNANSWERABLE,
}
ABSTAIN = "<quotes>\nNONE\n</quotes>\n<answer>\nNOT_IN_CONTRACT\n</answer>"


def _format(quotes: list[tuple[str, str]], answer: str) -> str:
    lines = "\n".join(f'[{clause}] "{text}"' for clause, text in quotes)
    return f"<quotes>\n{lines}\n</quotes>\n<answer>\n{answer}\n</answer>"


def _answer(tier: str, prompt: str, attempt: int) -> str:
    question = re.search(r"<question>(.*?)</question>", prompt, re.S).group(1).strip()
    visible = set(re.findall(r'<clause id="([^"]+)"', prompt))
    can_abstain = "NOT_IN_CONTRACT" in prompt
    entry = KEY.get(question, UNANSWERABLE)
    flaw = entry.get(tier)
    if flaw and (flaw["always"] or attempt == 0):
        required = {flaw["if_visible"]} if "if_visible" in flaw else set(entry["needs"])
        if required <= visible:
            return _format(flaw.get("quotes", entry.get("quotes", [])), flaw.get("answer", entry.get("answer", "")))
    if entry["needs"] is not None and set(entry["needs"]) <= visible:
        return _format(entry["quotes"], entry["answer"])
    if can_abstain:
        return ABSTAIN
    # Nothing in the prompt says what to do when the answer is missing, so the
    # model does what models do: it writes something plausible.
    clause = max(visible - {"preamble"}, default="preamble")
    return _format([(clause, "The parties shall agree the position on this matter in good faith.")],
                   f"The agreement leaves this to be agreed between the parties in good faith [{clause}].")


def _s(value: object, quote: str | None = None, clause: str | None = None) -> dict:
    return {"value": value, "quote": quote, "clause": clause}


def _d(amount: object, unit: str) -> dict:
    return {"amount": amount, "unit": unit}


NOT = _s("not stated")
TERMS = {
    MSA: {
        "effective_date": _s("2025-03-01", 'is made on 1 March 2025 (the "Effective Date")', "preamble"),
        "governing_law": _s("England and Wales", "This Agreement is governed by the laws of England and Wales.", "14.1"),
        "initial_term": _s(_d(36, "months"), "continues for an initial term of 36 months", "3.1"),
        "auto_renewal": _s(True, "this Agreement renews automatically for successive periods of 12 months", "3.2"),
        "renewal_notice": _s(_d(90, "days"), "written notice of non-renewal at least 90 days before the end of the then-current term", "3.2"),
        "payment_terms": _s(_d(45, "days"), "Customer shall pay each undisputed invoice within 45 days of receipt.", "4.2"),
        "convenience_termination_notice": _s(_d(120, "days"), "Customer may terminate this Agreement for convenience at any time after the first 12 months by giving 120 days' written notice.", "5.2"),
        "liability_cap": _s("100% of the Fees paid or payable in the 12-month period, with exceptions",
                            "each party's total liability arising under or in connection with this Agreement in any 12-month period is limited to 100% of the Fees paid or payable in that period", "9.1"),
        "breach_notification": _s(_d(48, "hours"), "within 48 hours of becoming aware of it", "7.2"),
    },
    NDA: {
        "effective_date": _s("2026-09-14", "is made on 14 September 2026", "preamble"),
        "governing_law": _s("State of New York", "This Agreement is governed by the laws of the State of New York.", "7.1"),
        "initial_term": _s(_d(2, "years"), "continues for two (2) years", "4.1"),
        "auto_renewal": NOT, "renewal_notice": NOT, "payment_terms": NOT,
        "convenience_termination_notice": _s(_d(30, "days"), "Either party may terminate this Agreement at any time by giving thirty (30) days' written notice.", "4.2"),
        "liability_cap": NOT,
        "breach_notification": _s(_d(72, "hours"), "The recipient shall notify the discloser within 72 hours of becoming aware of any unauthorised disclosure of Confidential Information.", "3.2"),
    },
}


def _with(contract: str, **changes: dict) -> dict:
    return {**copy.deepcopy(TERMS[contract]), **changes}


# What each tier returns on its first, second, ... attempt at each contract.
_WRONG_NOTICE = _s(_d(30, "days"), "fails to remedy it within 30 days of written notice of the breach", "5.1")
_WRONG_PAYMENT = _s(_d(14, "days"), "return or destroy all Confidential Information within 14 days", "5.1")
EXTRACTIONS = {
    ("large", MSA): [
        # A quote shortened with an ellipsis, and prose around the JSON.
        "Here are the key terms:\n```json\n" + json.dumps(_with(MSA, liability_cap=_s(
            TERMS[MSA]["liability_cap"]["value"], "each party's total liability ... is limited to 100% of the Fees paid or payable in that period", "9.1")), indent=1) + "\n```",
        json.dumps(TERMS[MSA], indent=1),
    ],
    ("large", NDA): [json.dumps(TERMS[NDA], indent=1)],
    ("small", MSA): [
        # A string where an integer belongs, and a cure period mistaken for a notice period.
        json.dumps(_with(MSA, payment_terms=_s(_d("45 days", "days"), TERMS[MSA]["payment_terms"]["quote"], "4.2"),
                         convenience_termination_notice=_WRONG_NOTICE), indent=1),
        json.dumps(_with(MSA, convenience_termination_notice=_WRONG_NOTICE), indent=1),
    ],
    ("small", NDA): [
        # An invented liability cap, and a deadline for returning documents read as payment terms.
        json.dumps(_with(NDA, payment_terms=_WRONG_PAYMENT, liability_cap=_s(
            "Limited to direct damages", "Each party's liability under this Agreement is limited to direct damages.", "7.3")), indent=1),
        json.dumps(_with(NDA, payment_terms=_WRONG_PAYMENT), indent=1),
    ],
}


def scripted(tier: str) -> ScriptedModel:
    """`tier` is "small" or "large"."""

    def policy(messages: Sequence[Message], system: str, tools: Sequence[ToolSpec]) -> str:
        first = str(messages[0]["content"])
        attempt = sum(1 for m in messages if m["role"] == "assistant")
        if "<question>" in first:
            return _answer(tier, system + first, attempt)
        contract = re.search(r'<contract id="([^"]+)"', system).group(1)
        replies = EXTRACTIONS[(tier, contract)]
        return replies[min(attempt, len(replies) - 1)]

    return ScriptedModel(policy, name=f"lexa-{tier}")
