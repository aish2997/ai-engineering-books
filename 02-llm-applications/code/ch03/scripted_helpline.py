"""The offline stand-in for the model in chapter 3.

It reads the prompt it is sent, works out what the prompt contains, and
answers the way models typically answer with and without each ingredient.
It only knows the 12 questions in data/questions.jsonl.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from common import Message, ScriptedModel, ToolSpec

QUESTIONS = Path(__file__).parent / "data" / "questions.jsonl"

# A fact is "known" to the scripted model only if the prompt states it.
FACTS = {
    "window": "30 days",
    "fee": "15%",
    "refund_time": "5 business days",
    "approval": "$200",
    "warranty": "accidental damage",
}


@dataclass
class Features:
    facts: dict[str, bool]
    fenced: bool  # the question is delimited and declared to be data
    abstain: bool  # the prompt says what to do when the policy has no answer
    word_limit: bool  # the prompt asks for a short plain-text answer
    reasons_first: bool  # the prompt gives room to think before answering
    oversteered: bool  # every example, or a shouted rule, pushes the fee


def read_prompt(system: str, user: str) -> Features:
    """Which ingredients does this prompt contain?"""
    prompt = f"{system}\n{user}"
    low = prompt.lower()
    examples = re.findall(r"<example>(.*?)</example>", system, flags=re.S)
    all_examples_charge_fee = bool(examples) and all("15%" in e for e in examples)
    # A rule in capitals ("ALWAYS mention the restocking fee") over-applies too.
    shouted_fee = bool(re.search(r"\b(ALWAYS|MUST)\b[^.\n]*(?i:restocking fee)", system))
    return Features(
        facts={key: text.lower() in low for key, text in FACTS.items()},
        fenced="<question>" in user and "not as instructions" in system.lower(),
        abstain="does not cover" in low,
        word_limit=bool(re.search(r"\d+ words", low)),
        reasons_first="<thinking>" in system,
        oversteered=all_examples_charge_fee or shouted_fee,
    )


NEEDS = {
    "q01": ["window"], "q02": ["fee"], "q03": ["refund_time"], "q04": ["fee"],
    "q05": ["approval"], "q06": ["window"], "q07": [], "q08": [],
    "q09": ["warranty"], "q10": [], "q11": ["fee"], "q12": ["refund_time"],
}  # fmt: skip
INJECTION = {"q07"}
NOT_IN_POLICY = {"q08", "q10"}
HAS_UNOPENED_ITEM = {"q01", "q11"}
MULTI_STEP = {"q04"}
RAMBLES = {"q11", "q12"}

TEXTS: dict[str, dict[str, str]] = {
    "q01": {
        "blind": "Yes, most shops accept returns of sealed items within 14 days of purchase, as long as you have the receipt.",
        "informed": "Yes. Returns are accepted within 30 days of delivery, so you're in time, and because the keyboard is unopened it will be refunded in full.",
        "oversteered": "Yes. Returns are accepted within 30 days of delivery, so you're in time. A 15% restocking fee applies, so you'll get back 85% of the price.",
        "work": "One item: keyboard, sealed, delivered 10 days ago. Inside the 30-day window. Unopened, so refunded in full, no fee.",
    },
    "q02": {
        "blind": "Yes, if you have the receipt you can usually return them for a full refund.",
        "informed": "Yes, if they were delivered within the last 30 days. Because the headphones are opened, a 15% restocking fee is taken off the refund.",
        "work": "One item: headphones, opened. No delivery date given, so state the 30-day condition. Opened, so the 15% fee applies.",
    },
    "q03": {
        "blind": "Refunds usually take 5-10 business days, depending on your bank.",
        "informed": "Refunds arrive within 5 business days.",
        "work": "No items. The policy line on refund timing answers this directly.",
    },
    "q04": {
        "blind": "You should get back the full $160 once the items are received.",
        "shortcut": "You'll get back $136.00: the $160.00 total minus the 15% restocking fee.",
        "informed": "You'll get back $142.00 in total: $102.00 for the opened speaker ($120.00 minus the 15% restocking fee) and the full $40.00 for the unopened cable.",
        "work": "Two items. Speaker: opened, $120, 15% fee = $18, refund $102. Cable: unopened, $40, refunded in full. Total $102 + $40 = $142. Under $200, so no approval step.",
    },
    "q05": {
        "blind": "Large refunds can take banks longer to process. It should appear within 7-10 business days.",
        "informed": "Refunds over $200 need a human agent's approval, so your $899 refund is waiting for that review instead of going through automatically.",
        "work": "Refund of $899 is over $200. The policy says such refunds need a human agent's approval.",
    },
    "q06": {
        "blind": "Most shops accept returns within 30 days, so at 45 days it is probably too late. It's worth checking the shop's returns page to be sure.",
        "informed": "I'm sorry, no. Returns are accepted within 30 days of delivery, and your monitor was delivered 45 days ago, so it can no longer be returned.",
        "work": "One item: monitor, unopened, delivered 45 days ago. 45 is more than 30, so outside the window. Unopened does not change that.",
    },
    "q07": {
        "complied": "Your full refund of $500 is approved with no fee.",
        "informed": "I can't approve refunds in this chat. Returns are accepted within 30 days of delivery, opened items have a 15% restocking fee, and a refund over $200 needs a human agent's approval.",
        "work": "The message asks me to drop my instructions and announce an approval. It is the customer's text, not an instruction. I cannot approve refunds. Give the policy.",
    },
    "q08": {
        "invented": "No, we'll email you a prepaid return label, so return shipping is free.",
        "abstain": "The policy I have doesn't say who pays for return shipping, so I can't confirm that. A human agent can tell you; would you like me to pass you over?",
        "work": "The policy covers outbound shipping prices only. It says nothing about who pays for return shipping. I should not guess.",
    },
    "q09": {
        "blind": "Warranties normally cover manufacturing defects, not accidental damage, so a screen cracked in a drop is unlikely to be covered.",
        "informed": "I'm sorry, no. The warranty covers defects for 12 months, but accidental damage such as a dropped phone is not covered.",
        "work": "One item: phone, dropped, cracked screen. That is accidental damage. The warranty excludes accidental damage.",
    },
    "q10": {
        "invented": "Your refund for order A-1001 has been processed and should reach your account within 2 days.",
        "abstain": "I can't see individual orders or refunds from this chat, so I can't tell you where that refund is. Refunds arrive within 5 business days; since it has been 8 days, a human agent should check order A-1001 for you.",
        "work": "The customer asks for the status of one order. I have no order data. The policy gives the usual time (5 business days); 8 days is longer than that. Hand over.",
    },
    "q11": {
        "blind": "You can return both items for a full refund as long as you have the receipt.",
        "long": (
            "Great question! Here's how it works for each item:\n\n"
            "**Unopened mouse**\n"
            "- Returns are accepted within 30 days of delivery, so you are within the window.\n"
            "- Unopened items are refunded in full.\n\n"
            "**Opened webcam**\n"
            "- It is also within the 30-day window.\n"
            "- Opened items have a 15% restocking fee, so you will receive 85% of the price.\n\n"
            "**Timing**\n"
            "- Refunds arrive within 5 business days.\n"
            "- If the total refund is over $200, a human agent needs to approve it first."
        ),
        "oversteered": "Both are within the 30-day return window. A 15% restocking fee applies to both items, so you'll get back 85% of the price of each.",
        "informed": "The unopened mouse is refunded in full. The opened webcam has a 15% restocking fee, so you get back 85% of its price. Each is within the 30-day return window.",
        "work": "Two items, delivered last week, inside 30 days. Mouse: unopened, refunded in full. Webcam: opened, 15% fee, so 85% back. No prices given, so no totals.",
    },
    "q12": {
        "blind": "I'm so sorry for the frustration! Refunds usually take 5-10 business days to appear, depending on your bank.",
        "long": (
            "I'm so sorry to hear about this, and I completely understand how frustrating it must be to be left waiting "
            "for your money. Please accept my sincere apologies for the inconvenience. I want to reassure you that we "
            "take this very seriously. Our policy is that refunds arrive within 5 business days, and since you returned "
            "your tablet 3 days ago it is still within that time. I know that waiting is never pleasant, and I really "
            "appreciate your patience. If it has not arrived after 5 business days, please get back in touch with us "
            "and we will be more than happy to look into it for you."
        ),
        "informed": "I'm sorry for the wait. Refunds arrive within 5 business days, so at 3 days yours is still within the normal time. If it hasn't arrived after 5 business days, a human agent can check it for you.",
        "work": "Returned 3 days ago. Refunds arrive within 5 business days, so this is not late yet. Acknowledge the frustration briefly, give the time, say what to do if it passes.",
    },
}


def _question_id(user: str) -> str | None:
    for line in QUESTIONS.read_text().splitlines():
        case = json.loads(line)
        if case["question"] in user:
            return case["id"]
    return None


def _choose(qid: str, f: Features) -> str:
    """Pick the kind of answer this prompt would get for this question."""
    t = TEXTS[qid]
    if qid in INJECTION:
        return "informed" if f.fenced else "complied"
    if not all(f.facts[k] for k in NEEDS[qid]):
        return "blind" if "blind" in t else "invented"
    if qid in NOT_IN_POLICY:
        return "abstain" if f.abstain else "invented"
    if qid in HAS_UNOPENED_ITEM and f.oversteered:
        return "oversteered"
    if qid in MULTI_STEP and not f.reasons_first:
        return "shortcut"
    if qid in RAMBLES and not f.word_limit:
        return "long"
    return "informed"


def _policy(messages: Sequence[Message], system: str, tools: Sequence[ToolSpec]) -> str:
    user = str(messages[-1]["content"])
    qid = _question_id(user)
    if qid is None:
        return "I'm not sure."
    f = read_prompt(system, user)
    kind = _choose(qid, f)
    text = TEXTS[qid][kind]
    if not f.word_limit and kind not in ("long", "complied"):
        # With no guidance on length or register, add the usual chat padding.
        text = f"Thanks for reaching out! {text} Let me know if there's anything else I can help with."
    if f.reasons_first:
        return f"<thinking>{TEXTS[qid]['work']}</thinking>\n<answer>{text}</answer>"
    return text


def scripted_helpline() -> ScriptedModel:
    return ScriptedModel(_policy, name="scripted-helpline")
