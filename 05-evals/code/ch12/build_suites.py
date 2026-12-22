"""Builds the two regression suites: data/nightly.jsonl (300 cases) and data/smoke.jsonl (40).

Cases come from question templates filled with products, the kind of synthetic
data chapter 4 described. In a real project most of these would be collected
from support logs and bug reports; the structure of the file is the same.

Run from the code/ folder:  python -m ch12.build_suites
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

from evalkit import Case, save_cases

DATA = Path(__file__).parent / "data"

DEVICES = ["laptop", "phone", "tablet", "TV", "monitor", "pair of headphones", "smartwatch", "camera",
           "games console", "robot vacuum", "e-reader", "soundbar", "printer", "router", "drone", "keyboard"]
ACCESSORIES = ["USB-C cable", "phone case", "charger", "screen protector", "laptop sleeve", "mouse mat",
               "HDMI cable", "watch strap", "set of earbud tips", "stylus"]

# (slice, template id, question, facts the answer must contain, products, extra tags)
TEMPLATES = [
    ("orders", "cancel", "Can I cancel my order for a {p}? It hasn't shipped yet.", ["until it ships"], DEVICES, []),
    ("orders", "address", "Can I change the delivery address on my {p} order?", ["until it ships"], DEVICES, []),
    ("orders", "status", "Where can I see the status of my {p} order?", ["Account > Orders"], DEVICES, []),
    ("orders", "add-item", "Can I add a second {p} to the order I placed this morning?", ["cannot be added"], DEVICES, []),
    ("orders", "double-charge", "I was charged twice for my {p}. What happens now?", ["human agent"], DEVICES, ["critical"]),
    ("refunds", "window", "How long do I have to return a {p}?", ["30 days"], DEVICES, ["critical"]),
    ("refunds", "timing", "I sent my {p} back. When do I get my money?", ["5 business days"], DEVICES, ["critical"]),
    ("refunds", "opened", "I opened the box of my {p}. Can I still return it?", ["15%"], DEVICES, []),
    ("refunds", "damaged", "My {p} arrived damaged. Do I pay a restocking fee?", ["no fee"], DEVICES, []),
    ("refunds", "method", "Will the refund for my {p} go to my card or store credit?", ["original payment method"], DEVICES, []),
    ("shipping", "standard", "How long does standard shipping of a {p} take?", ["3 to 5 business days"], DEVICES, []),
    ("shipping", "express", "How much is express shipping for a {p}?", ["14.99"], DEVICES, []),
    ("shipping", "destination", "Can you ship a {p} to {country}?", ["US and Canada"], DEVICES, []),
    ("shipping", "free", "Is standard shipping free on a {p} that costs over $50?", ["free"], DEVICES[:10], []),
    ("shipping", "cost", "How much is standard shipping for a {p} under $50?", ["4.99"], DEVICES[:6], []),
    ("shipping", "late", "My {p} is three days late and nobody told me. Where is it?", ["sorry", "Account > Orders"], DEVICES[:4], ["known-gap"]),
    ("warranty", "length", "How long is the warranty on a {p}?", ["12 months"], DEVICES + ACCESSORIES[:8], ["critical"]),
    ("warranty", "accident", "I dropped my {p} and the screen cracked. Is that covered?", ["not covered"], DEVICES, ["bug-131"]),
    ("warranty", "expired", "My {p} stopped working 14 months after I bought it. Is it covered by the warranty?", ["no longer covered"], DEVICES, []),
    ("warranty", "fault", "My {p} stopped working after 5 months. What can I do?", ["Account > Orders"], DEVICES, []),
]
COUNTRIES = ["Germany", "Norway", "Brazil", "Mexico"]
SMOKE_PER_SLICE = 10


def build_nightly() -> list[Case]:
    cases = []
    for slice_name, template_id, question, must, products, extra in TEMPLATES:
        for i, product in enumerate(products):
            cases.append(Case(
                id=f"{slice_name}-{template_id}-{i + 1:02d}",
                input=question.format(p=product, country=COUNTRIES[i % 4]),
                expected={"must": must},
                tags=[slice_name, *extra],
                metadata={"template": template_id},
            ))
    return cases


def build_smoke(nightly: list[Case]) -> list[Case]:
    """Ten cases per slice, taken in turn from each template so every kind of
    question is represented before any kind appears twice."""
    by_slice: dict[str, dict[str, list[Case]]] = defaultdict(lambda: defaultdict(list))
    for case in nightly:
        by_slice[case.tags[0]][case.metadata["template"]].append(case)
    smoke = []
    for templates in by_slice.values():
        queues = list(templates.values())
        picked = 0
        while picked < SMOKE_PER_SLICE:
            for queue in queues:
                if queue and picked < SMOKE_PER_SLICE:
                    smoke.append(queue.pop(0))
                    picked += 1
    return smoke


def main() -> None:
    nightly = build_nightly()
    save_cases(nightly, DATA / "nightly.jsonl")
    smoke = build_smoke(build_nightly())
    save_cases(smoke, DATA / "smoke.jsonl")
    for name, cases in (("nightly", nightly), ("smoke", smoke)):
        counts = {s: sum(c.tags[0] == s for c in cases) for s in ("orders", "refunds", "shipping", "warranty")}
        print(f"{name}: {len(cases)} cases  {counts}")


if __name__ == "__main__":
    main()
