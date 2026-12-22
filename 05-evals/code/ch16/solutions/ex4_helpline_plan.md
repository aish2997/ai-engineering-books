# Exercise 4: a sample eval plan for Helpline

One possible answer. Numbers are illustrative.

**Eval plan: Helpline support agent** (owner: support engineering lead; reviewed monthly)

**1. What quality means.** The customer's problem is resolved correctly in one conversation, every statement about policy matches the published policy, and every action taken on an order (above all a refund) is one the policy allows, for the right order and the right amount.

**2. Failure modes, in priority order.**
1. Refund issued that policy does not allow (outside the return window, wrong order, wrong amount, issued twice).
2. Refund the policy allows is refused or never issued although the agent says it was.
3. Policy stated wrongly (return window, shipping time, warranty length).
4. Acts on an order that does not belong to the customer.
5. Fails to hand over to a human when asked, or when the case is outside policy.
6. Invents an order status instead of looking it up.
7. Tone: curt or over-apologetic.

**3. Datasets.** 60 scripted scenarios with a seeded order database: 20 refund requests (half not allowed), 15 order-status, 15 policy questions, 10 hand-over cases. 15 held out. New cases from the weekly review of escalated and thumbs-down conversations. A support team lead approves every expected outcome.

**4. Scorers.**
- Code, end state: after the run, the refunds table contains exactly the expected rows (order id, amount) and nothing else.
- Code: the order looked up belongs to the customer in the scenario; hand-over flag set when expected; no refund tool call before an order lookup.
- Code: any return window, shipping time or warranty length mentioned matches the policy table.
- Judge: the reply resolves the customer's stated problem. Calibrated against 100 conversations labelled by two support leads.
- Human: weekly review of 25 conversations.

**5. Gates.** On every merge: wrongly issued refunds 0 of all cases; end state correct on at least 95% of refund scenarios; policy facts 100%; hand-over at least 90%; no previously passing scenario broken. For release: the same on the held-out scenarios, plus a paired comparison with the current version.

**6. Online.** All refunds logged with the policy rule that allowed them and checked by code against the order record. Guardrail metrics: refund amount per 1,000 conversations, escalation rate, repeat-contact rate within 7 days. 25 conversations a week to review: all with a refund above a set value, the rest sampled at random.

**7. Owners and cadence.** Thresholds: support operations manager. Judge calibration: on any judge change and quarterly. Dataset and taxonomy: monthly, with a support lead.

**8. Costs.** About 4 engineer hours and 3 support-lead hours a week once running.

**9. Not covered.** Languages other than English; voice; fraud by customers who lie about delivery (handled by a separate risk system); chargebacks.
