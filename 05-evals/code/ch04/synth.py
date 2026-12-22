"""Generate synthetic Helpline cases along explicit dimensions.

The code decides *what* each case is about (topic, user type, difficulty and
the intents that fix the expected answer). The model is asked only to phrase
it as a customer message. Output is a file of candidates for a person to
review; nothing here goes into the dataset unreviewed.

    python -m ch04.synth
"""

from __future__ import annotations

import itertools
import random
import re
from pathlib import Path

from common import ScriptedModel, get_model
from evalkit import Case, save_cases

from .helpline import INTENTS, make_case

DATA = Path(__file__).parent / "data"

TOPICS = ["orders", "refunds", "shipping", "warranty"]
USER_TYPES = ["first-time buyer", "frustrated repeat customer", "business buyer"]
DIFFICULTIES = ["direct", "vague", "multi_part"]
VARIANTS = [1, 2]

PROMPT = """Write one message that a customer might send to the support chat of an online electronics shop.

Topic: {topic}
What they want to know: {intents}
User type: {user_type}
Difficulty: {difficulty}
Variant: {variant}

Difficulty meanings: "direct" asks the question plainly; "vague" describes the situation without naming what they want; "multi_part" asks about every item listed in one message.
Reply with the customer's message only."""


def plan_cells(seed: int = 4) -> list[dict]:
    """One row per combination of the dimensions, with intents chosen in code."""
    rng = random.Random(seed)
    cells = []
    for topic, user_type, difficulty, variant in itertools.product(TOPICS, USER_TYPES, DIFFICULTIES, VARIANTS):
        in_topic = [name for name in DIRECT if INTENTS[name].topic == topic]
        intents = [rng.choice(in_topic)]
        if difficulty == "multi_part":
            others = [n for n in DIRECT if n not in intents]
            intents.append(rng.choice(others))
        cells.append({"topic": topic, "user_type": user_type, "difficulty": difficulty, "variant": variant, "intents": intents})
    return cells


# ---- the scripted "writer" model: a stand-in for a real model -------------

DIRECT = {
    "order_status": ["Where is my order? I'd like to track it.", "Can you tell me the status of my order?"],
    "cancel_order": ["How do I cancel an order?", "Is it too late to cancel what I ordered yesterday?"],
    "change_address": ["Can I change the delivery address on an order?", "I typed the wrong address. Can it be fixed?"],
    "refund_time": ["How long until I see my refund?", "When does the refund show up on my card?"],
    "return_window": ["How long do I have to return something?", "Can I still return an item after three weeks?"],
    "express": ["Do you offer express shipping?", "Is next day delivery available?"],
    "free_shipping": ["Is there a shipping fee?", "Do I pay for shipping on a small order?"],
    "shipping_time": ["How long does shipping take?", "How many days does standard shipping take?"],
    "warranty_length": ["How long is the warranty?", "What guarantee do your products come with?"],
    "warranty_damage": ["I dropped my tablet. Is that under warranty?", "My screen cracked last night. Does the warranty help?"],
}
VAGUE = {
    "order_status": ["My parcel still isn't here.", "I ordered ten days ago and have heard nothing."],
    "cancel_order": ["I think I bought the wrong thing an hour ago."],
    "change_address": ["I'm moving next week and my order is on its way to the old flat."],
    "refund_time": ["I sent the item back a while ago and my bank balance hasn't changed."],
    "return_window": ["This monitor isn't really what I wanted."],
    "express": ["I need this before Saturday."],
    "free_shipping": ["Checkout added an extra charge I did not expect."],
    "shipping_time": ["When should I expect it at my door?"],
    "warranty_length": ["My headphones are a year and a half old now and I kept the receipt."],
    "warranty_damage": ["My laptop had a small accident with a cup of tea."],
}
OPENERS = {
    "first-time buyer": ["Hi, this is my first order with you. ", "Hello, I'm new here. "],
    "frustrated repeat customer": ["This is the third time I'm writing. ", "I've ordered from you for years and this is getting annoying. "],
    "business buyer": ["We buy equipment for a 40-person office. ", "I manage purchasing for our company. "],
}


def _field(prompt: str, name: str) -> str:
    return re.search(rf"^{name}: (.*)$", prompt, re.MULTILINE).group(1)


def _scripted_writer(prompt: str, system: str) -> str:
    intents = _field(prompt, "What they want to know").split(", ")
    user_type, difficulty = _field(prompt, "User type"), _field(prompt, "Difficulty")
    variant = int(_field(prompt, "Variant"))
    table = VAGUE if difficulty == "vague" else DIRECT
    # Short phrase lists mean variant 2 often repeats variant 1, as real models do.
    parts = [table[i][(variant - 1) % len(table[i])] for i in intents]
    text = OPENERS[user_type][(variant - 1) % 2] + " Also: ".join(parts)
    if user_type == "business buyer" and difficulty == "direct" and variant == 2:
        return "Sure! Here is a customer message:\n\n" + text  # ignores "message only"
    if _field(prompt, "Topic") == "warranty" and difficulty == "vague" and variant == 2:
        # Drifts off the brief: Helpline has no trade-in policy to answer from.
        return OPENERS[user_type][1] + "Do you give a trade-in discount if I send back my old laptop?"
    return text


writer = get_model(ScriptedModel(_scripted_writer, name="writer-scripted"))


def generate(cells: list[dict]) -> list[Case]:
    cases = []
    for n, cell in enumerate(cells, 1):
        prompt = PROMPT.format(**{**cell, "intents": ", ".join(cell["intents"])})
        text = writer.complete(prompt).text.strip()
        tags = [t for t, d in (("multi_intent", "multi_part"), ("vague", "vague")) if cell["difficulty"] == d]
        cases.append(make_case(f"syn-{n:03d}", text, cell["intents"], tags, "synthetic", user_type=cell["user_type"], difficulty=cell["difficulty"]))
    return cases


if __name__ == "__main__":
    cells = plan_cells()
    cases = generate(cells)
    path = DATA / "synthetic_candidates.jsonl"
    save_cases(cases, path)
    print(f"{len(TOPICS)} topics x {len(USER_TYPES)} user types x {len(DIFFICULTIES)} difficulties x {len(VARIANTS)} variants = {len(cells)} candidates")
    print(f"wrote {path.relative_to(DATA.parent.parent)}\n")
    for case in (cases[0], cases[2], cases[5], cases[11], cases[69]):
        print(f"{case.id} {case.tags}\n  {case.input!r}")
