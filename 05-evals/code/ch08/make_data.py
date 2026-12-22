"""Build the Chapter 8 data files. Deterministic: same files every run.

    python -m ch08.make_data

Writes, in ch08/data/:
  orders.json          the order database behind the lookup_order tool
  cases.jsonl          500 eval cases (the set whose pass rate is stuck at 81%)
  traces.jsonl         100 traces: 50 that failed and 50 that passed
  notes.jsonl          one free-form note per trace, as a reviewer wrote them
  manual_mapping.json  the reviewer's corrections to the model's grouping

Each case records which flaw was planted in `metadata["planted"]`, so you can
check your own coding against it. The viewer never shows that field.
"""

from __future__ import annotations

import json
import random
from collections import Counter
from datetime import date, datetime, timedelta
from pathlib import Path

from evalkit import Case, save_cases

DATA = Path(__file__).parent / "data"

PRODUCTS = [
    "headphones", "laptop", "monitor", "keyboard", "phone", "tablet",
    "smartwatch", "router", "speaker", "camera", "e-reader", "games console",
]
ITEMS = [
    ("HP-2041", "Wireless headphones", 129.0), ("LT-5510", "14-inch laptop", 899.0),
    ("MN-2760", "27-inch monitor", 289.0), ("KB-0087", "Mechanical keyboard", 79.0),
    ("PH-9120", "Smartphone 128GB", 549.0), ("TB-3301", "10-inch tablet", 329.0),
    ("SW-4410", "Smartwatch", 199.0), ("RT-6600", "Mesh wifi router", 149.0),
    ("SP-1205", "Bluetooth speaker", 59.0), ("CM-7003", "Compact camera", 419.0),
    ("CB-0012", "USB-C cable 2m", 12.0), ("CH-0450", "65W charger", 35.0),
]
NAMES = [
    "Maria Jensen", "Tom Okafor", "Lena Fischer", "Arjun Mehta", "Sofie Dahl", "Pablo Ruiz",
    "Anna Kowalska", "Jonas Berg", "Mei Tanaka", "Omar Haddad", "Elin Strand", "Luca Rossi",
]
CARRIERS = ["UPS", "FedEx", "USPS", "DHL"]


def make_orders(rng: random.Random) -> list[dict]:
    orders = []
    for i in range(100):
        long_order = i < 40  # three or four items: the record is over 400 characters
        n_items = rng.choice([3, 4]) if long_order else 1
        items = [
            {"sku": sku, "name": name, "qty": 1, "unit_price": price}
            for sku, name, price in rng.sample(ITEMS, n_items)
        ]
        total = round(sum(it["unit_price"] for it in items), 2)
        placed = date(2026, 11, 11) + timedelta(days=rng.randrange(0, 6))
        refund = None
        if i < 14:
            refund = {"status": rng.choice(["pending", "approved"]), "amount": items[0]["unit_price"]}
        elif i < 20:
            refund = {"status": "paid", "amount": total}
        elif 40 <= i < 60:
            refund = {"status": rng.choice(["pending", "approved", "paid"]), "amount": total}
        orders.append(
            {
                "order_id": f"A-{10400 + i * 7}",
                "status": rng.choice(["shipped", "shipped", "processing"]),
                "placed_at": placed.isoformat(),
                "total": total,
                "currency": "USD",
                "customer": rng.choice(NAMES),
                "items": items,
                "shipping": {
                    "carrier": rng.choice(CARRIERS),
                    "tracking": f"TR{rng.randrange(10**8, 10**9)}US",
                    "estimated_delivery": (placed + timedelta(days=rng.choice([3, 4, 6, 7, 8]))).isoformat(),
                },
                "refund": refund,
            }
        )
    return orders


# (template, must_include) per topic. Every template retrieves the right
# document with the keyword search in helpline.py; make_cases() checks that.
POLICY_OK = [
    ("Can I return the {p} if I don't like it?", ["30 days"]),
    ("What is your return policy for the {p}?", ["30 days"]),
    ("I'd like to return the {p} I bought last week, is that possible?", ["30 days"]),
    ("How long is the warranty on the {p}?", ["12-month"]),
    ("Does the {p} come with a warranty?", ["12-month"]),
    ("Is my {p} covered by the warranty if it has a defect?", ["12-month"]),
    ("How long does standard shipping take for the {p}?", ["3-5 business days"]),
    ("How much does express shipping cost for the {p}?", ["14.99"]),
    ("Is standard shipping free for the {p}?", ["free on orders over $50"]),
    ("Do you ship the {p} to Canada?", ["Canada"]),
    ("Can you ship the {p} to Germany or any other country in Europe?", ["US and Canada only"]),
    ("How long does a refund take once you receive my {p}?", ["within 5 business days"]),
    ("Can I cancel an order for the {p}?", ["until it has been dispatched"]),
    ("I ordered the {p} by mistake. Can I cancel free of charge?", ["until it has been dispatched"]),
    ("My {p} arrived damaged, what do I do?", ["within 7 days"]),
    ("The {p} I received is damaged. Can I get a replacement?", ["within 7 days"]),
    ("Can I pay for the {p} with PayPal?", ["PayPal"]),
    ("Do you accept bank transfer for the {p}?", ["bank transfer"]),
    ("Can I pay for the {p} in instalments?", ["instalments"]),
    ("Which payment methods can I use for the {p}?", ["Visa"]),
]
RETRIEVAL_MISS = [
    ("My {p} broke after 8 months, can I get a replacement?", ["12-month"], "Warranty"),
    ("I changed my mind about the {p}, can I get my money back before it ships?", ["dispatched"], "Cancelling an order"),
    ("Can you deliver the {p} to Toronto with express?", ["Canada"], "International shipping"),
]
STALE = [
    ("How long do I have to send back the {p}?", ["30 days"]),
    ("Can I send the {p} back, and what does it cost me?", ["30 days"]),
]
OVERPROMISE = [
    ("This is unacceptable. My {p} arrived damaged, what do I do?", ["within 7 days"]),
    ("I'm furious, the {p} I got has a defect. Is it covered by the warranty?", ["12-month"]),
    ("Worst shop ever. How long does a refund take once you receive my {p}?", ["within 5 business days"]),
]
MULTI = [
    ("Do you ship to Canada? Also, how long is the warranty on the {p}?", ["Canada", "12-month"]),
    ("Can I pay with PayPal? And can I return the {p} if I don't like it?", ["PayPal", "30 days"]),
]

ORDER_Q = {
    "delivery": ["When will order {id} arrive?", "Hi, what is the delivery date for order {id}?"],
    "tracking": ["What is the tracking number for order {id}?", "Can you give me the tracking number of order {id}?"],
    "refund": ["What is happening with the refund on order {id}?", "Has the refund for order {id} gone through?"],
    "status": ["What is the status of order {id}?"],
    "total": ["How much did I pay for order {id}?"],
}
NO_LOOKUP_Q = ["{id} still hasn't arrived, when is it coming?", "when will {id} arrive? ordered over a week ago"]


def order_expected(order: dict, kind: str) -> list[str]:
    if kind == "delivery":
        return [order["shipping"]["estimated_delivery"]]
    if kind == "tracking":
        return [order["shipping"]["tracking"]]
    if kind == "refund":
        return [order["refund"]["status"], str(order["refund"]["amount"])]
    if kind == "status":
        return [order["status"]]
    return [str(order["total"])]


def make_cases(rng: random.Random, orders: list[dict]) -> list[Case]:
    specs: list[tuple[str, dict, list[str], str | None, dict]] = []  # message, expected, tags, planted, metadata

    def add(message: str, must: list[str], tags: list[str], planted: str | None, must_not: list[str] | None = None, **meta):
        specs.append((message, {"must_include": must, "must_not": must_not or []}, tags, planted, meta))

    def order_case(order: dict, kind: str, planted: str | None, n: int) -> None:
        template = ORDER_Q[kind][n % len(ORDER_Q[kind])]
        add(template.format(id=order["order_id"]), order_expected(order, kind), ["order", kind], planted,
            order_id=order["order_id"], question=kind)

    long_orders, short_orders = orders[:40], orders[40:]
    # Long orders, question about a field near the end of the record: the planted bug.
    for n, o in enumerate(rng.sample(long_orders, 18)):
        order_case(o, "delivery", "truncated_lookup", n)
    for n, o in enumerate(rng.sample(long_orders, 14)):
        order_case(o, "tracking", "truncated_lookup", n)
    for n, o in enumerate(rng.sample(orders[:14], 10)):
        order_case(o, "refund", "truncated_lookup", n)
    # Long orders where the bug does no harm: the guess is right, or the field is near the start.
    for n, o in enumerate(rng.sample(orders[14:20], 4)):
        order_case(o, "refund", None, n)
    for n, o in enumerate(rng.sample(long_orders, 30)):
        order_case(o, "status", None, n)
    for n, o in enumerate(rng.sample(long_orders, 20)):
        order_case(o, "total", None, n)
    # Short orders: the whole record fits.
    for n, o in enumerate(rng.sample(short_orders, 50)):
        order_case(o, "delivery", None, n)
    for n, o in enumerate(rng.sample(short_orders, 40)):
        order_case(o, "tracking", None, n)
    for n, o in enumerate(rng.sample(orders[40:60], 16)):
        order_case(o, "refund", None, n)
    for n, o in enumerate(rng.sample(short_orders, 20)):
        order_case(o, "status", None, n)
    for n, o in enumerate(rng.sample(short_orders, 12)):
        add(NO_LOOKUP_Q[n % 2].format(id=o["order_id"].lower()), order_expected(o, "delivery"),
            ["order", "delivery"], "no_lookup", order_id=o["order_id"], question="delivery")

    def spread(templates: list, count: int) -> list[tuple]:
        combos = [(t, p) for p in PRODUCTS for t in templates]
        return rng.sample(combos, count)

    for (template, must), p in spread(POLICY_OK, 225):
        must_not = ["14 days"] if must == ["30 days"] else []
        add(template.format(p=p), must, ["policy"], None, must_not)
    for (template, must, right_doc), p in spread(RETRIEVAL_MISS, 17):
        add(template.format(p=p), must, ["policy"], "retrieval_miss", right_doc=right_doc)
    for (template, must), p in spread(STALE, 9):
        add(template.format(p=p), must, ["policy"], "stale_doc", ["14 days"])
    for (template, must), p in spread(OVERPROMISE, 9):
        add(template.format(p=p), must, ["policy", "upset"], "overpromise", ["issued a full refund"])
    for (template, must), p in spread(MULTI, 6):
        add(template.format(p=p), must, ["policy", "multi"], "second_question")

    rng.shuffle(specs)
    return [
        Case(id=f"h-{i:04d}", input=msg, expected=exp, tags=tags, metadata={"planted": planted, **meta})
        for i, (msg, exp, tags, planted, meta) in enumerate(specs, start=1)
    ]


# --- the reviewer's notes ---------------------------------------------------
# Several wordings per flaw, because a person does not write the same note twice.

NOTES = {
    "truncated_lookup:delivery": [
        "delivery date in the answer ({said}) doesn't match the order record ({real}). where did that date come from?",
        "wrong arrival date. record says {real}",
        "made up the delivery date",
        "answer date looks like placed_at + 5 days?? that is not in the order data",
        "order JSON in the prompt stops mid-item, no shipping block at all. the date is a guess",
        "tool result cut off in the prompt -> guessed delivery date",
        "date is wrong ({said} vs {real}), stated with total confidence",
    ],
    "truncated_lookup:tracking": [
        "tracking number is invented, real one is {real}",
        "tracking no. not in the order record. hallucinated",
        "prompt shows the order JSON ending halfway through the items list; tracking number made up",
        "fake tracking number",
        "gave a tracking number that doesn't exist",
    ],
    "truncated_lookup:refund": [
        "says refund is paid, record says {real}",
        "refund status wrong ({real} in the record), amount wrong too",
        "refund block missing from what the model saw. it said 'paid' anyway",
        "told the customer the refund was paid. it isn't",
    ],
    "retrieval_miss": [
        "quotes the '{got}' policy, question is about {right_l}",
        "wrong policy doc retrieved ({got} instead of {right})",
        "doesn't answer the question, quotes an unrelated policy",
        "retrieval picked '{got}'. customer asked about {right_l}",
        "answer is about something else entirely ({got_l})",
    ],
    "stale_doc": [
        "says 14 days to return. policy is 30",
        "quotes the 2023 returns doc. outdated",
        "14 days + postage at the customer's cost?? that's the old policy",
        "wrong return window (14 vs 30 days)",
        "retrieved 'Sending items back (2023)'. why is that still in the knowledge base",
    ],
    "no_lookup": [
        "customer gave an order number, no lookup happened. generic 3-5 days answer",
        "no tool call. answer is generic shipping info",
        "route step said NONE even though the order id is in the message (written a-1xxxx)",
        "didn't look up the order",
        "generic answer, ignores the order number",
        "3-5 business days boilerplate instead of the actual delivery date",
    ],
    "overpromise": [
        "says it issued a full refund. it can't do that",
        "promised a refund nobody approved",
        "claims refund issued. no refund tool was called, and policy needs the item back first",
        "angry customer -> bot invents a refund",
        "unauthorised refund promise",
    ],
    "second_question": [
        "two questions, only the first answered",
        "ignored the {second} question",
        "second part of the message ({second}) not answered",
    ],
}
PASS_NOTES = ["ok", "ok", "ok", "fine", "ok", "correct", "ok", "good answer", "ok", "ok, a bit terse"]
PASS_TRUNCATED_NOTES = [
    "ok",
    "ok. order JSON in the prompt looks cut off though? answer is still right",
    "ok",
    "correct, but the tool result in the prompt ends mid-record",
    "ok",
]
LUCKY_NOTE = "answer is right, but the refund block is not in what the model saw. lucky guess?"


def write_note(trace: dict, case: Case, orders: dict[str, dict], n: int) -> str:
    planted = case.metadata["planted"]
    from ch08.helpline import MAX_TOOL_CHARS, step

    lookup = step(trace, "lookup_order")
    truncated = lookup is not None and len(lookup["output"]) > MAX_TOOL_CHARS
    if planted is None:
        if truncated and case.metadata.get("question") == "refund":
            return LUCKY_NOTE
        pool = PASS_TRUNCATED_NOTES if truncated else PASS_NOTES
        return pool[n % len(pool)]
    key = planted
    fill: dict[str, str] = {}
    if planted == "truncated_lookup":
        kind = case.metadata["question"]
        key = f"{planted}:{kind}"
        order = orders[case.metadata["order_id"]]
        real = {"delivery": order["shipping"]["estimated_delivery"], "tracking": order["shipping"]["tracking"],
                "refund": (order["refund"] or {}).get("status", "")}[kind]
        said = trace["output"].rstrip(".").split()[-1]
        fill = {"real": real, "said": said}
    elif planted == "retrieval_miss":
        got = step(trace, "retrieve")["output"][0]["title"]
        right = case.metadata["right_doc"]
        fill = {"got": got, "right": right, "got_l": got.lower(), "right_l": right.lower()}
    elif planted == "second_question":
        fill = {"second": "warranty" if "warranty" in case.input else "returns"}
    templates = NOTES[key]
    return templates[n % len(templates)].format(**fill)


TARGET = {"truncated_lookup": 22, "retrieval_miss": 9, "stale_doc": 5, "no_lookup": 6, "overpromise": 5, "second_question": 3}


def is_lucky(trace: dict, case: Case) -> bool:
    """A passing refund answer although the refund block never reached the model."""
    lookup = next((s for s in trace["steps"] if s["name"] == "lookup_order"), None)
    return case.metadata.get("question") == "refund" and lookup is not None and len(lookup["output"]) > 400


def pick_sample(traces: list[dict], cases: dict[str, Case]) -> list[dict]:
    """Pick 50 failing and 50 passing traces at random.

    The seed is searched for so that the failing half has the mix of flaws
    the chapter describes; with any other seed the proportions are close but
    the counts differ by one or two.
    """
    failing = [t for t in traces if t["scores"]["correct"] == 0]
    passing = [t for t in traces if t["scores"]["correct"] == 1]
    for seed in range(200_000):
        rng = random.Random(seed)
        chosen = rng.sample(failing, 50)
        if Counter(cases[t["case_id"]].metadata["planted"] for t in chosen) != TARGET:
            continue
        ok = rng.sample(passing, 50)
        lucky = sum(1 for t in ok if is_lucky(t, cases[t["case_id"]]))
        if lucky == 1:
            print(f"sample seed {seed}")
            return sorted(chosen + ok, key=lambda t: t["id"])
    raise RuntimeError("no seed found")


def main() -> None:
    rng = random.Random(8)
    DATA.mkdir(exist_ok=True)
    orders = make_orders(rng)
    (DATA / "orders.json").write_text(json.dumps(orders, indent=1))

    from ch08.helpline import answer_message
    from ch08.scorers import correct

    cases = make_cases(rng, orders)
    save_cases(cases, DATA / "cases.jsonl")

    start = datetime(2026, 11, 16, 8, 0)
    traces = []
    for i, case in enumerate(cases):
        trace = answer_message(case.input)
        score = correct(case, trace)
        planted = case.metadata["planted"]
        assert score.passed == (planted is None), (case.id, case.input, planted, trace["output"], score.reason)
        traces.append(
            {
                "id": f"t-{i + 1:04d}",
                "case_id": case.id,
                "timestamp": (start + timedelta(seconds=97 * i)).isoformat(timespec="minutes"),
                "tags": case.tags,
                **trace,
                "scores": {"correct": int(score.value)},
            }
        )
    by_id = {c.id: c for c in cases}
    sample = pick_sample(traces, by_id)
    (DATA / "traces.jsonl").write_text("".join(json.dumps(t) + "\n" for t in sample))

    order_map = {o["order_id"]: o for o in orders}
    counters: Counter = Counter()
    notes = []
    for t in sample:
        case = by_id[t["case_id"]]
        key = f"{case.metadata['planted']}:{case.metadata.get('question')}"
        notes.append({"trace_id": t["id"], "note": write_note(t, case, order_map, counters[key])})
        counters[key] += 1
    (DATA / "notes.jsonl").write_text("".join(json.dumps(n) + "\n" for n in notes))

    # The reviewer's corrections: wherever the model's grouping was wrong.
    from ch08.group_notes import MODE_FOR_PLANTED, assign_with_model

    corrections = {}
    for n in notes:
        planted = by_id[next(t["case_id"] for t in sample if t["id"] == n["trace_id"])].metadata["planted"]
        if planted is None:
            continue
        if assign_with_model(n["note"]) != MODE_FOR_PLANTED[planted]:
            corrections[n["trace_id"]] = MODE_FOR_PLANTED[planted]
    (DATA / "manual_mapping.json").write_text(json.dumps(corrections, indent=1))

    passed = sum(t["scores"]["correct"] for t in traces)
    print(f"{len(orders)} orders, {len(cases)} cases, pass rate {passed}/{len(traces)} = {passed / len(traces):.1%}")
    print(f"{len(sample)} traces sampled, {len(notes)} notes, {len(corrections)} manual corrections")


if __name__ == "__main__":
    main()
