"""Generate the labelled Helpline ticket dataset used in this chapter.

Run from the code/ folder:  python -m ch12.generate_tickets

The data is synthetic. Each ticket is assembled from phrase fragments, then
roughened (lower-casing, typos, dropped punctuation) so that it reads like
something typed into a support form. About one ticket in six is deliberately
hard: it mentions two topics, or is too vague to place with confidence. The
seed is fixed, so the script always writes the same file.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

SEED = 12
N_TICKETS = 1000
OUT = Path(__file__).parent / "data" / "tickets.jsonl"

# Share of traffic per category. Real queues are lopsided, so this one is too.
CATEGORIES: dict[str, float] = {
    "order_status": 0.22,
    "return_request": 0.15,
    "refund_status": 0.14,
    "shipping_info": 0.12,
    "product_question": 0.12,
    "warranty_claim": 0.10,
    "cancel_or_change": 0.09,
    "payment_billing": 0.06,
}

ITEMS = [
    "headphones", "laptop", "phone case", "monitor", "keyboard", "tablet", "smart watch",
    "router", "charger", "speaker", "webcam", "mouse", "TV", "earbuds", "power bank",
    "printer", "SSD", "soundbar", "e-reader", "HDMI cable",
]

CORES: dict[str, list[str]] = {
    "order_status": [
        "Where is my order {order}?",
        "My {item} still hasn't arrived and it has been {days} days.",
        "Can you tell me when order {order} will get here?",
        "The tracking for {order} has not updated since last week.",
        "I ordered a {item} {days} days ago and have heard nothing.",
        "It says delivered but I never got the {item}.",
        "Any update on {order}? It was due yesterday.",
        "Tracking number for my {item} doesn't work.",
        "Has my {item} been dispatched yet?",
        "Order {order} is stuck on processing, what is going on?",
        "My package with the {item} seems to be lost in transit.",
        "Still waiting for {order}. When does it arrive?",
        "Status of my order please, number is {order}.",
        "The courier says they tried to deliver my {item} but nobody came.",
    ],
    "shipping_info": [
        "How long does standard shipping take?",
        "Do you ship to Canada?",
        "How much is express delivery for a {item}?",
        "Is shipping free if I spend over $50?",
        "Do you deliver to PO boxes?",
        "What are the delivery options for a {item}?",
        "Can I get next-day delivery?",
        "Do you ship to the UK or only the US?",
        "What does shipping cost on a small order?",
        "If I order a {item} today, how fast is express?",
        "Which courier do you use for deliveries?",
        "Is there a shipping fee to Alaska?",
        "Do you offer weekend delivery?",
        "How many business days is standard delivery?",
    ],
    "return_request": [
        "I want to return the {item} I bought.",
        "How do I send back my {item}? It is not what I expected.",
        "I need a return label for order {order}.",
        "Can I return a {item} that I already opened?",
        "The {item} doesn't fit my setup, I'd like to send it back.",
        "Please start a return for {order}.",
        "What is your return policy on an opened {item}?",
        "I changed my mind about the {item}, how do I return it?",
        "Is there a restocking fee if I return the {item}?",
        "I got the wrong colour {item} and want to return it.",
        "Am I still inside the return window? I received the {item} {days} days ago.",
        "Want to exchange the {item} for a different model, or just return it.",
        "Where do I post my {item} to return it?",
        "Returning {order}. Do I need the original box?",
    ],
    "refund_status": [
        "When will I get my refund for {order}?",
        "I returned the {item} {days} days ago and still have no money back.",
        "My refund hasn't shown up on my card.",
        "You said the refund takes 5 business days and it has been {days}.",
        "The refund for my {item} was less than I paid, why?",
        "How long do refunds take to reach my bank?",
        "I was promised a refund for {order} and nothing has arrived.",
        "Did you receive my returned {item}? I'm waiting on the refund.",
        "Refund for {order} still pending, can you check?",
        "Why was 15% taken off my refund?",
        "I only got part of my money back for the {item}.",
        "Where is my refund? Order {order}.",
        "Has the refund for my {item} been processed yet?",
        "Money for the returned {item} has not come through.",
    ],
    "warranty_claim": [
        "My {item} stopped working after {months} months.",
        "The {item} won't turn on any more, is it under warranty?",
        "The screen on my {item} has dead pixels, can I claim on the warranty?",
        "My {item} is faulty, it keeps switching itself off.",
        "The battery in my {item} died after {months} months. Is that covered?",
        "I'd like to make a warranty claim for my {item}.",
        "The {item} arrived fine but broke after {months} months of normal use.",
        "Does the warranty cover a {item} that I dropped?",
        "One side of my {item} no longer works. It is {months} months old.",
        "My {item} has a defect, the button is stuck.",
        "How do I get my {item} repaired or replaced under warranty?",
        "The {item} is making a buzzing noise, I think it is defective.",
        "Is my {item} still under the 12 month warranty?",
        "The charging port on my {item} failed, what are my options?",
    ],
    "cancel_or_change": [
        "Please cancel order {order}.",
        "I need to change the delivery address on {order}.",
        "I ordered the wrong {item}, can I cancel before it ships?",
        "Can I change the address? I'm moving next week.",
        "Cancel my order for the {item} please.",
        "I put the wrong postcode on {order}, can you fix it?",
        "Is it too late to cancel {order}?",
        "I want to swap the {item} in my order for a different colour before it goes out.",
        "Ordered twice by mistake, please cancel one of them.",
        "Can you add a {item} to order {order} before it ships?",
        "Need to update the shipping address on my order.",
        "Stop my order {order}, I don't need the {item} now.",
        "How do I cancel an order that is still processing?",
        "Wrong apartment number on {order}, please correct it.",
    ],
    "payment_billing": [
        "I was charged twice for order {order}.",
        "My card was declined but the money left my account.",
        "Can I get an invoice for {order}?",
        "Do you accept PayPal?",
        "There is a charge from you on my statement that I don't recognise.",
        "The discount code didn't apply to my {item}.",
        "Why was I charged tax on the {item}?",
        "I need a VAT receipt for my {item}.",
        "Payment failed three times at checkout.",
        "Can I pay for a {item} in instalments?",
        "You charged me $14.99 for shipping I didn't choose.",
        "The price at checkout was higher than on the product page.",
        "I need to update the card on my account.",
        "Double payment taken for {order}, please check.",
    ],
    "product_question": [
        "Does the {item} work with a Mac?",
        "Is the {item} compatible with Android?",
        "What is the battery life of the {item}?",
        "Does the {item} come with a charger in the box?",
        "Which {item} do you recommend for gaming?",
        "Is the {item} waterproof?",
        "What is the difference between the two {item} models?",
        "Will the {item} be back in stock soon?",
        "How do I set up my new {item}?",
        "Does this {item} support Bluetooth 5?",
        "What size is the {item}? I need the dimensions.",
        "Can the {item} be wall mounted?",
        "How do I pair the {item} with my phone?",
        "Does the {item} have a USB-C port?",
    ],
}

# Pairs that turn up together in real tickets: (the topic mentioned in passing,
# the topic the customer actually wants handled).
MIXED_PAIRS = [
    ("order_status", "refund_status"),
    ("order_status", "cancel_or_change"),
    ("shipping_info", "order_status"),
    ("return_request", "refund_status"),
    ("warranty_claim", "return_request"),
    ("return_request", "warranty_claim"),
    ("product_question", "warranty_claim"),
    ("product_question", "return_request"),
    ("payment_billing", "refund_status"),
    ("refund_status", "payment_billing"),
    ("cancel_or_change", "order_status"),
    ("shipping_info", "cancel_or_change"),
    ("order_status", "payment_billing"),
    ("warranty_claim", "product_question"),
]

# Too short or too general to place with confidence. The label is what the
# support agent found out the ticket was about after replying.
VAGUE = [
    ("I need help with my order {order}.", ["order_status", "cancel_or_change", "return_request", "payment_billing"]),
    ("Problem with my {item}.", ["warranty_claim", "product_question", "return_request"]),
    ("Please call me about {order}.", ["order_status", "refund_status", "payment_billing"]),
    ("The {item} is not right.", ["return_request", "warranty_claim", "product_question"]),
    ("Question about delivery.", ["shipping_info", "order_status"]),
    ("Money issue with my last order.", ["refund_status", "payment_billing"]),
    ("Can someone look at {order} for me?", ["order_status", "cancel_or_change", "refund_status"]),
    ("Not happy with the {item}, what can I do?", ["return_request", "warranty_claim"]),
]

OPENERS = ["", "", "", "Hi,", "Hello,", "Hi there,", "Hey,", "Good morning,", "Hello team,", "Quick question."]
CLOSERS = ["", "", "", "Thanks.", "Thank you!", "Please help.", "Thanks in advance.", "Pls reply asap", "Cheers", "Regards"]
ASIDES = [
    "It was a gift for my son.",
    "I've been a customer for years.",
    "This is the second time I'm writing.",
    "I'm travelling next week so it is urgent.",
    "I ordered it during the sale.",
    "My order number is {order}.",
    "I bought it last month.",
    "I already checked Account > Orders.",
]
LINKS = ["Also,", "But what I really need:", "Anyway,", "More importantly,", "On top of that,", "So now:", "And"]


def _fill(text: str, rng: random.Random) -> str:
    return text.format(
        item=rng.choice(ITEMS),
        order=f"A-{rng.randint(1000, 9999)}",
        days=rng.randint(3, 21),
        months=rng.randint(2, 14),
    )


def _typo(word: str, rng: random.Random) -> str:
    if len(word) < 5 or not word.isalpha():
        return word
    i = rng.randint(1, len(word) - 3)
    if rng.random() < 0.5:
        return word[:i] + word[i + 1] + word[i] + word[i + 2 :]  # swap two letters
    return word[:i] + word[i + 1 :]  # drop a letter


def _roughen(text: str, rng: random.Random) -> str:
    """Make the text look typed in a hurry."""
    if rng.random() < 0.30:
        text = text.lower()
    if rng.random() < 0.20:
        text = text.replace(".", "").replace(",", "").replace("?", "")
    words = text.split()
    if rng.random() < 0.35:
        i = rng.randrange(len(words))
        words[i] = _typo(words[i], rng)
    return " ".join(words)


def _wrap(core: str, rng: random.Random) -> str:
    parts = [rng.choice(OPENERS), core]
    if rng.random() < 0.30:
        parts.append(rng.choice(ASIDES))
    parts.append(rng.choice(CLOSERS))
    return _roughen(_fill(" ".join(p for p in parts if p), rng), rng)


def make_ticket(i: int, rng: random.Random) -> dict:
    kind = rng.choices(["clear", "mixed", "vague"], weights=[0.83, 0.12, 0.05])[0]
    second = None
    if kind == "clear":
        label = rng.choices(list(CATEGORIES), weights=list(CATEGORIES.values()))[0]
        core = rng.choice(CORES[label])
    elif kind == "mixed":
        second, label = rng.choice(MIXED_PAIRS)
        aside, request = rng.choice(CORES[second]), rng.choice(CORES[label])
        # Usually the passing remark comes first and the request second, but not always.
        if rng.random() < 0.75:
            core = f"{aside} {rng.choice(LINKS)} {request[0].lower()}{request[1:]}"
        else:
            core = f"{request} {aside}"
    else:
        template, options = rng.choice(VAGUE)
        label, core = rng.choice(options), template
        second = next(o for o in options if o != label)
    return {
        "id": f"T-{i:04d}",
        "text": _wrap(core, rng),
        "label": label,
        "kind": kind,
        "other_topic": second,
    }


def main() -> None:
    rng = random.Random(SEED)
    tickets = [make_ticket(i, rng) for i in range(1, N_TICKETS + 1)]
    OUT.parent.mkdir(exist_ok=True)
    with OUT.open("w") as f:
        for t in tickets:
            f.write(json.dumps(t) + "\n")
    kinds = {k: sum(t["kind"] == k for t in tickets) for k in ("clear", "mixed", "vague")}
    print(f"wrote {len(tickets)} tickets to {OUT.relative_to(Path(__file__).parent.parent)}")
    print(f"kinds: {kinds}")
    for cat in CATEGORIES:
        print(f"  {cat:<18} {sum(t['label'] == cat for t in tickets):>4}")


if __name__ == "__main__":
    main()
