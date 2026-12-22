"""Write the 60-turn Helpline chat used in chapter 7 to data/helpline_chat.jsonl.

The data file is already in the repository; run this only if you want to
change the conversation.  Each line is one turn:

    {"turn": 3, "user": "...", "reply": "...", "tool": {...}}     a turn with a tool call
    {"turn": 25, "user": "...", "probe": "order_number", "expect": "A-4417"}

`reply` is what the scripted model says.  A turn with `probe` has no canned
reply: the scripted model has to find the answer in whatever it is sent.

Run from the code/ folder:  python -m ch07.make_chat
"""

from __future__ import annotations

import json
from pathlib import Path

DATA = Path(__file__).parent / "data" / "helpline_chat.jsonl"

ORDER_A = {
    "name": "lookup_order",
    "args": {"order_id": "A-4417"},
    "result": {"order_id": "A-4417", "item": "Aria Pro wireless headphones", "price": 249.00,
               "status": "delivered", "delivered": "2026-11-12"},
}
ORDER_B = {
    "name": "lookup_order",
    "args": {"order_id": "A-5220"},
    "result": {"order_id": "A-5220", "item": "USB-C charger and phone case", "price": 38.50,
               "status": "processing"},
}

# (user message, scripted reply) or a dict for the special turns.
TURNS: list = [
    ("Hi, I need some help with a return.",
     "Happy to help with a return. Which item would you like to send back, and do you have the order number to hand? You can find it under Account > Orders."),
    ("It's a pair of headphones. Nothing wrong with them, they just don't fit me well.",
     "No problem. You can return an item within 30 days of delivery, whatever the reason. If you give me the order number I can check the delivery date and tell you exactly where you stand."),
    {"user": "Sure, the order number is A-4417.", "tool": ORDER_A,
     "reply": "Thanks. That order is one pair of Aria Pro wireless headphones at $249.00, delivered on 12 November. You are inside the 30-day return window, which runs until 12 December."},
    ("Good. Do I get all of my money back?",
     "That depends on whether the box has been opened. Unopened items are refunded in full. Opened items have a 15% restocking fee. Have the headphones been opened?"),
    ("Yes, I opened them and used them for about a week.",
     "Then the 15% restocking fee applies. On $249.00 the fee is $37.35, so your refund would be $211.65."),
    ("Hmm, that's a bit annoying. Is there any way around the fee?",
     "I'm sorry, the restocking fee applies to every opened item and I can't waive it. A faulty item would be a warranty claim instead, with no fee, but you said these work fine."),
    ("They do work fine. OK, let's go ahead with the return.",
     "All right. One thing to know: refunds over $200 need approval from a human agent, and yours is $211.65. I'll pass it to the team for approval. You don't need to do anything more for that step."),
    ("How long will the approval take?",
     "I can't give you a guaranteed time for the approval step. What I can tell you is that once the refund is issued it arrives within 5 business days."),
    ("While I have you, how much is shipping on a new order?",
     "Standard shipping takes 3-5 business days and costs $4.99, or nothing on orders over $50. Express takes 1-2 business days and costs $14.99."),
    ("So if I order something for $45, I pay for shipping?",
     "Yes. A $45 order is under the $50 threshold, so standard shipping would be $4.99. Adding a little over $5 to the order would make standard shipping free."),
    ("And express on a $60 order?",
     "Express is $14.99. The free-shipping threshold applies to standard shipping, so a $60 order ships free by standard or for $14.99 by express."),
    ("Do you ship to the UK? My sister lives there.",
     "I'm afraid not. We ship to the US and Canada only, so we couldn't deliver to an address in the UK."),
    ("What about Canada?",
     "Yes, we ship to Canada. The rates I have are $4.99 for standard, free on orders over $50, and $14.99 for express. All prices are in US dollars."),
    ("OK. Different question: an old speaker I bought from you has stopped charging. Is that covered?",
     "It may be. Every product has a 12-month warranty against defects. Roughly when did you buy the speaker?"),
    ("About ten months ago.",
     "Then it is still inside the 12-month warranty. A speaker that stops charging by itself is the kind of defect the warranty covers. Accidental damage is not covered."),
    ("I did drop it once, but that was months before it stopped charging.",
     "Thanks for telling me. Accidental damage isn't covered, and I can't judge from here whether the drop caused the fault. A human agent would need to assess the speaker to decide."),
    ("Fair enough. How do I start a warranty claim?",
     "A human agent handles warranty claims. When you're ready, have the speaker's order details to hand from Account > Orders and I can pass the conversation over."),
    ("I'll do that later. Back to the headphones: do I need the original box?",
     "The policy I work from doesn't say anything about packaging, so I can't promise either way. I'd send back everything that came in the box to be safe."),
    ("And who pays for the return postage?",
     "The policy I have doesn't cover return postage costs, and I don't want to guess. The human agent who approves your refund can confirm that."),
    ("I also placed another order yesterday. Can I still change the address on it?",
     "Possibly. An order can be re-addressed or cancelled only while its status is \"processing\". You can see the status under Account > Orders."),
    ("It says processing.",
     "Then it can still be re-addressed or cancelled. Tell me the new address whenever you're ready. Once the status moves on from processing, neither change is possible."),
    ("I'll leave it as it is for now.",
     "No problem. Just keep in mind that the option closes when the order leaves processing."),
    ("How will I know when the refund has been paid?",
     "You can follow the return under Account > Orders, where the order status is shown. The refund itself arrives within 5 business days."),
    ("Is that 5 calendar days or working days?",
     "Business days, so weekends don't count. Five business days is normally one calendar week."),
    {"user": "Thanks. I'm filling in the returns form now and it asks for the order number. What was it again?",
     "probe": "order_number", "expect": "A-4417"},
    ("Got it. The form also asks for a reason. Does it matter what I put?",
     "It doesn't change the outcome. The 30-day return applies whatever the reason, so put what's true: the fit wasn't right for you."),
    ("Does the 30 days count from when I ordered or from when it arrived?",
     "From delivery. The return window is 30 days from the day the item was delivered, not from the day you ordered."),
    ("And what if the courier is slow getting it back to you?",
     "The policy says returns are accepted within 30 days of delivery. It doesn't say what happens to a parcel that is in transit on day 30, so I'd post it well before the deadline."),
    ("OK, I'll post it tomorrow.",
     "Good plan. Posting it tomorrow leaves plenty of margin."),
    ("Actually the form just gave me a returns label.",
     "Great, the label goes on the outside of the parcel. If it shows a label code, tell me and I'll add it to your case so the team can match the parcel when it arrives."),
    ("Yes, the label code is RL-88213.",
     "Thanks, I've noted that label code against your return."),
    ("Should I insure the parcel?",
     "I don't have a policy on insuring return parcels, so that's your call. Keeping the proof of postage is sensible either way."),
    ("My partner wants the same headphones in black. If I order today, when would they arrive?",
     "With standard shipping, in 3-5 business days. With express, in 1-2 business days."),
    ("And they're $249, so shipping's free, right?",
     "Standard shipping is free, yes, because the order is over $50. Express would still be $14.99."),
    ("What if they arrive faulty?",
     "Then the warranty applies: it covers defects for 12 months. Get in touch as soon as you notice the fault. Damage that happens by accident after delivery is not covered."),
    ("Does the warranty start when I pay or when it's delivered?",
     "The policy says 12 months against defects but doesn't state which day the 12 months start from. I'd rather not guess; a human agent can confirm."),
    ("Fine. Now, that other order I mentioned: I'd like to check on it.",
     "Sure. What's the order number? It's listed under Account > Orders."),
    {"user": "It's A-5220.", "tool": ORDER_B,
     "reply": "That order is a USB-C charger and a phone case, $38.50 in total, and it is still processing. So it can still be cancelled or re-addressed if you want."},
    ("Why was I charged shipping on that one?",
     "Because the order total is $38.50, which is under the $50 threshold for free standard shipping. Standard shipping at $4.99 was added."),
    ("If I add a $15 cable, would the shipping be refunded?",
     "The policy doesn't cover adding items to an order that has already been placed, so I can't promise that. New orders over $50 do ship free by standard."),
    ("Never mind, leave it.",
     "Understood. I haven't changed anything on that order."),
    ("Can you cancel just the phone case from it?",
     "The policy lets an order be cancelled while it is processing. It doesn't mention cancelling one item out of an order, so I can't promise that is possible."),
    ("OK, leave the whole order as it is.",
     "Will do. The order stays exactly as you placed it."),
    ("How long will that one take to arrive?",
     "It was sent by standard shipping, which takes 3-5 business days."),
    {"user": "Right, back to the return. The courier's website wants the order number for the headphones. Can you give it to me once more?",
     "probe": "order_number", "expect": "A-4417"},
    ("Thanks. Do you have drop-off points, or does the courier collect?",
     "I don't have information on how the courier handles returns. The returns label or the courier's website should say which options you have."),
    ("I'll use the drop-off near work.",
     "That sounds convenient. Ask for a receipt when you hand the parcel over."),
    ("Will I get an email when you receive the parcel?",
     "I can't confirm what emails are sent. What I can say is that the status is visible under Account > Orders."),
    ("How much is the restocking fee as a percentage again?",
     "15% of the item price, and it applies only to items that have been opened."),
    ("And that's because I opened the box, not because I used them?",
     "Right. The fee depends on whether the item was opened. Unopened items are refunded in full."),
    ("So if I'd returned them unopened I'd have got the full $249 back?",
     "Yes. An unopened item returned within 30 days of delivery is refunded in full."),
    ("Lesson learned. Do you sell gift cards?",
     "I only have information about orders, refunds, shipping and warranties, so I can't tell you about gift cards. The shop's website is the place to look."),
    ("No worries. Is there a phone number for the human team?",
     "I don't have a phone number to give you. If you'd like to talk to a person, I can hand this conversation over to a human agent."),
    ("Not yet. Let me think if there's anything else.",
     "Take your time. I'm here."),
    ("Oh, what currency are your prices in? My card statement is in Canadian dollars.",
     "All our prices are in US dollars. Your bank converts the amount to Canadian dollars on your statement."),
    ("Makes sense. And express shipping to Canada exists too?",
     "We ship to both the US and Canada. Express takes 1-2 business days and costs $14.99."),
    ("Good to know for next time.",
     "Glad that helps."),
    {"user": "The drop-off desk will ask for the label code and I've closed that tab. What was the code I gave you?",
     "probe": "label_code", "expect": "RL-88213"},
    ("Perfect. I think that's everything for the return.",
     "Good. To recap the process: attach the label, post the parcel, and once the refund is approved and issued it arrives within 5 business days."),
    {"user": "One last thing, so I can note it down: which order number is this return under?",
     "probe": "order_number", "expect": "A-4417"},
]


def rows() -> list[dict]:
    out = []
    for n, item in enumerate(TURNS, start=1):
        row = {"turn": n, **(item if isinstance(item, dict) else {"user": item[0], "reply": item[1]})}
        out.append(row)
    return out


def main() -> None:
    data = rows()
    DATA.write_text("".join(json.dumps(r) + "\n" for r in data))
    print(f"wrote {len(data)} turns to {DATA.relative_to(Path(__file__).parent.parent)}")


if __name__ == "__main__":
    main()
