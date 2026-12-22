"""Generate Helpline's fictional support log: data/support_logs.jsonl.

Real logs cannot be printed in a book, so this script fabricates 400 tickets
with the properties that matter for this chapter: a skewed mix of topics,
many repeats of the same question, messages that ask two things at once,
typos, and personal data (emails, phone numbers, order ids, names).

    python -m ch04.make_logs
"""

from __future__ import annotations

import json
import random
from pathlib import Path

DATA = Path(__file__).parent / "data"

# Phrasings per intent. {order} and {product} are filled in per ticket.
PHRASINGS: dict[str, list[str]] = {
    "order_status": [
        "Where is my order?",
        "where is my order {order}",
        "My {product} hasn't arrived yet. Order {order}.",
        "Can you give me the status of my order {order}?",
        "How do I track order {order}?",
        "It's been a week and my {product} has not arrived.",
        "Still waiting on my {product}, any update?",
    ],
    "refund_time": [
        "How long does a refund take?",
        "I sent my {product} back on Monday, when do I get my refund?",
        "Still no refund for order {order}. How long does it take?",
        "When will I get my money back for the {product}?",
    ],
    "return_window": [
        "Can I return a {product} I bought two weeks ago?",
        "How long do I have to return my {product}?",
        "The {product} is not what I expected. Can I send it back?",
        "What's the return policy on a {product}?",
    ],
    "shipping_time": [
        "How long does shipping take?",
        "How long will delivery take for a {product}?",
        "How many days does standard shipping take?",
    ],
    "cancel_order": [
        "I need to cancel order {order}.",
        "Can I still cancel my {product} order?",
        "Please cancel {order}, I ordered the wrong {product}.",
    ],
    "warranty_length": [
        "How long is the warranty on the {product}?",
        "Does the {product} come with a guarantee?",
        "Is my {product} still under warranty? I bought it last year.",
    ],
    "free_shipping": [
        "Is there a shipping fee for a {product}?",
        "Do you have free shipping?",
        "What is the delivery cost?",
    ],
    "express": [
        "Do you have express delivery?",
        "I need the {product} by the weekend, is there a faster option?",
        "Can I get next day delivery on a {product}?",
    ],
    "change_address": [
        "I put the wrong address on order {order}. Can I change it?",
        "Can I change the delivery address for my {product}?",
    ],
    "warranty_damage": [
        "I dropped my {product} and it stopped working. Is that covered?",
        "My {product} screen cracked. Can I claim on the warranty?",
    ],
    "out_of_scope": [
        "Which {product} do you recommend for a student?",
        "Do you price match other shops?",
        "Can you help me set up my new {product}?",
    ],
}

# How often each intent shows up. Real traffic is lopsided like this.
WEIGHTS = {
    "order_status": 30, "refund_time": 14, "return_window": 12, "shipping_time": 10,
    "cancel_order": 8, "warranty_length": 6, "free_shipping": 5, "express": 5,
    "change_address": 5, "warranty_damage": 3, "out_of_scope": 2,
}

PRODUCTS = ["headphones", "laptop", "monitor", "keyboard", "phone", "tablet", "speaker", "charger", "webcam", "router"]
NAMES = ["Priya Raman", "Tom Okafor", "Elena Vasquez", "Jonas Berg", "Mei Tanaka", "Sam Whitfield", "Amara Diallo"]
JOINERS = [" Also, ", " And one more thing: ", " Second question: "]
TYPOS = {"receive": "recieve", "please": "plz", "delivery": "delivry", "weekend": "wekend", "because": "becuase", "waiting": "waitng", "expected": "expcted", "option": "optoin"}


def _message(rng: random.Random, intents: list[str]) -> str:
    parts = [rng.choice(PHRASINGS[i]) for i in intents]
    text = rng.choice(JOINERS).join(parts) if len(parts) > 1 else parts[0]
    return text.format(order=f"A-{rng.randint(10000, 99999)}", product=rng.choice(PRODUCTS))


def _add_personal_data(rng: random.Random, text: str, email: str) -> str:
    roll = rng.random()
    if roll < 0.12:
        text += f" You can reach me at {email}."
    elif roll < 0.20:
        n = rng.randint(100, 999)
        text += f" Call me on {rng.choice([f'+44 7700 900{n}', f'(555) 010-0{n}', f'555 010 0{n}'])}."
    elif roll < 0.25:
        text = f"Hi, my name is {rng.choice(NAMES)}. " + text
    return text


def _add_typos(rng: random.Random, text: str) -> str:
    for right, wrong in TYPOS.items():
        text = text.replace(right, wrong)
    return text.lower() if rng.random() < 0.5 else text


def make_logs(n: int = 400, seed: int = 11) -> list[dict]:
    rng = random.Random(seed)
    intents, weights = list(WEIGHTS), list(WEIGHTS.values())
    tickets = []
    for i in range(1, n + 1):
        chosen = [rng.choices(intents, weights)[0]]
        if rng.random() < 0.13:  # about one ticket in eight asks two things
            second = rng.choices(intents, weights)[0]
            if second != chosen[0] and "out_of_scope" not in (second, chosen[0]):
                chosen.append(second)
        email = f"{rng.choice(['p.raman', 'tom.ok', 'elena_v', 'jberg', 'mei.t', 'samw', 'amara'])}{rng.randint(1, 99)}@example.com"
        text = _add_personal_data(rng, _message(rng, chosen), email)
        if rng.random() < 0.10:
            text = _add_typos(rng, text)
        tickets.append(
            {
                "ticket_id": f"T-{20000 + i}",
                "received": f"2026-10-{rng.randint(1, 28):02d}",
                "customer_email": email,
                "message": text,
                # Set by the human agent who closed the ticket.
                "categories": chosen,
            }
        )
    return tickets


if __name__ == "__main__":
    tickets = make_logs()
    path = DATA / "support_logs.jsonl"
    path.write_text("".join(json.dumps(t) + "\n" for t in tickets))
    print(f"wrote {len(tickets)} tickets to {path.relative_to(DATA.parent.parent)}")
    for t in tickets[:3]:
        print(" ", t["message"])
