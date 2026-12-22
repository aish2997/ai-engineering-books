"""Generate Kvartal's corpus: 20 fictional quarterly reports and a question set.

Run from the code/ folder:  python -m corpus.build_kvartal

Everything here is invented. Five companies, four quarters of 2025 each. The
script is seeded, so it writes the same files every time:

  corpus/kvartal/<TICKER>-2025-Q<n>.md   the reports
  corpus/kvartal/facts.json              every figure, for checking answers
  corpus/kvartal/questions.jsonl         questions with answers and the
                                         report section that contains each

Each company talks about its sales in a different word (net sales, revenue,
turnover, ...). That is deliberate: it is what makes keyword search miss and
gives the later chapters something to fix.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

OUT = Path(__file__).parent / "kvartal"
QUARTERS = ["Q1", "Q2", "Q3", "Q4"]
QUARTER_NAME = {"Q1": "first quarter", "Q2": "second quarter", "Q3": "third quarter", "Q4": "fourth quarter"}

COMPANIES = [
    {
        "ticker": "NORD", "name": "Nordholm Industrier", "what": "industrial pumps and valves", "currency": "SEK",
        "sales_word": "net sales", "ceo": "Karin Ahlberg", "cfo": "Mats Lindqvist",
        "segments": ["Water Systems", "Process Industry", "Aftermarket Service"],
        "base": {"sales": 2140.0, "gross": 38.5, "opm": 11.2, "staff": 4210, "capex": 96.0},
        "drift": {"sales": 0.02, "gross": 0.5, "opm": 0.3, "staff": 25, "capex": 4.0},
    },
    {
        "ticker": "VNTR", "name": "Vintra Software", "what": "accounting software for small businesses", "currency": "SEK",
        "sales_word": "revenue", "ceo": "Jonas Bergström", "cfo": "Elin Sandberg",
        "segments": ["Subscriptions", "Payments", "Professional Services"],
        "base": {"sales": 612.0, "gross": 78.0, "opm": 18.4, "staff": 1320, "capex": 14.0},
        "drift": {"sales": 0.06, "gross": 0.3, "opm": 0.6, "staff": 40, "capex": 1.0},
    },
    {
        "ticker": "SOLV", "name": "Solvik Energi", "what": "wind and solar power generation", "currency": "NOK",
        "sales_word": "operating revenue", "ceo": "Ingrid Haugen", "cfo": "Per Dahl",
        "segments": ["Onshore Wind", "Solar", "Power Trading"],
        "base": {"sales": 1480.0, "gross": 52.0, "opm": 21.0, "staff": 890, "capex": 410.0},
        "drift": {"sales": 0.01, "gross": -0.8, "opm": -0.9, "staff": 12, "capex": 25.0},
    },
    {
        "ticker": "BREN", "name": "Brenna Retail", "what": "grocery stores and online grocery delivery", "currency": "DKK",
        "sales_word": "turnover", "ceo": "Mikkel Thomsen", "cfo": "Sofie Kragh",
        "segments": ["Stores", "Online", "Wholesale"],
        "base": {"sales": 8930.0, "gross": 24.1, "opm": 3.4, "staff": 15400, "capex": 205.0},
        "drift": {"sales": 0.015, "gross": 0.1, "opm": 0.1, "staff": -60, "capex": 6.0},
    },
    {
        "ticker": "KALD", "name": "Kaldera Pharma", "what": "generic and specialty medicines", "currency": "EUR",
        "sales_word": "sales", "ceo": "Helena Virtanen", "cfo": "Antti Koskinen",
        "segments": ["Generics", "Specialty Care", "Contract Manufacturing"],
        "base": {"sales": 318.0, "gross": 61.0, "opm": 14.8, "staff": 2750, "capex": 22.0},
        "drift": {"sales": 0.03, "gross": 0.4, "opm": 0.2, "staff": 18, "capex": 2.0},
    },
]

# One distinctive event per company and quarter. `q` is a question that does
# not reuse the report's wording; `a` is the short answer.
EVENTS: dict[tuple[str, str], dict[str, str]] = {
    ("NORD", "Q1"): {"text": "In February the group completed the acquisition of Tessmar Pumpen, a German maker of dosing pumps, for SEK 640 million.",
                     "q": "Which company did Nordholm buy in early 2025, and what did it pay?", "a": "Tessmar Pumpen, for SEK 640 million"},
    ("NORD", "Q2"): {"text": "A fire at the foundry in Västerås on 14 May stopped casting for nineteen days and cost an estimated SEK 85 million in lost output.",
                     "q": "How long was production halted after the blaze at Nordholm's foundry?", "a": "nineteen days"},
    ("NORD", "Q3"): {"text": "List prices were raised by 4.5 percent from 1 July to cover higher steel and energy costs.",
                     "q": "By how much did Nordholm put up its prices in the summer?", "a": "4.5 percent"},
    ("NORD", "Q4"): {"text": "The board proposes a dividend of SEK 6.25 per share for 2025, up from SEK 5.50.",
                     "q": "What payout to shareholders did Nordholm's board suggest for the year?", "a": "SEK 6.25 per share"},
    ("VNTR", "Q1"): {"text": "Vintra Pay, the invoice payments product, went live in Norway and Finland in March.",
                     "q": "In which countries did Vintra launch its payments product?", "a": "Norway and Finland"},
    ("VNTR", "Q2"): {"text": "Subscription prices for the Standard plan rose from SEK 349 to SEK 399 per month on 1 June.",
                     "q": "What does Vintra's Standard plan cost per month after the June change?", "a": "SEK 399"},
    ("VNTR", "Q3"): {"text": "Founder Jonas Bergström told the board he will step down as chief executive at the end of the year; Chief Product Officer Amira Hassan will succeed him on 1 January 2026.",
                     "q": "Who takes over as the boss of Vintra in 2026?", "a": "Amira Hassan"},
    ("VNTR", "Q4"): {"text": "An outage on 11 November left the service unavailable for six hours and led to SEK 9 million in service credits.",
                     "q": "How much did Vintra give back to customers after its November downtime?", "a": "SEK 9 million in service credits"},
    ("SOLV", "Q1"): {"text": "The 180 MW Fjellvind wind farm in Trøndelag entered commercial operation on 20 January.",
                     "q": "What is the capacity of the wind farm Solvik opened in January?", "a": "180 MW"},
    ("SOLV", "Q2"): {"text": "Low wind speeds reduced generation by 14 percent compared with the same quarter a year earlier.",
                     "q": "How far did Solvik's power output fall because of calm weather in the spring?", "a": "14 percent"},
    ("SOLV", "Q3"): {"text": "Solvik signed a ten-year power purchase agreement with the data centre operator Arctic Compute covering 320 GWh a year.",
                     "q": "Which customer signed a long-term electricity contract with Solvik, and for how much energy?", "a": "Arctic Compute, 320 GWh a year"},
    ("SOLV", "Q4"): {"text": "The company wrote down the value of the Sunnmøre solar project by NOK 260 million after grid connection was delayed to 2028.",
                     "q": "How large was the impairment Solvik took on its delayed solar project?", "a": "NOK 260 million"},
    ("BREN", "Q1"): {"text": "Brenna closed 12 unprofitable stores in Jutland and opened 3 new ones in Copenhagen.",
                     "q": "How many shops did Brenna shut at the start of the year?", "a": "12"},
    ("BREN", "Q2"): {"text": "A new automated warehouse in Køge began fulfilling online orders in April, with capacity for 40,000 orders a week.",
                     "q": "How many online orders a week can Brenna's new robotic warehouse handle?", "a": "40,000"},
    ("BREN", "Q3"): {"text": "A two-week strike by warehouse workers in September disrupted deliveries and reduced turnover by an estimated DKK 140 million.",
                     "q": "What did the walkout by Brenna's warehouse staff cost in lost sales?", "a": "DKK 140 million"},
    ("BREN", "Q4"): {"text": "The loyalty programme passed 2.1 million members in December, up from 1.7 million a year earlier.",
                     "q": "How many people belong to Brenna's rewards scheme?", "a": "2.1 million"},
    ("KALD", "Q1"): {"text": "The European Medicines Agency approved Renavix, Kaldera's treatment for chronic kidney disease, on 6 March.",
                     "q": "Which Kaldera drug won regulatory clearance in Europe in March?", "a": "Renavix"},
    ("KALD", "Q2"): {"text": "Kaldera recalled three batches of its generic metformin tablets after an impurity was found; the recall cost EUR 7 million.",
                     "q": "How much did pulling the contaminated diabetes tablets cost Kaldera?", "a": "EUR 7 million"},
    ("KALD", "Q3"): {"text": "A five-year contract manufacturing agreement with the US biotech Orlen Therapeutics, worth EUR 120 million in total, was signed in August.",
                     "q": "What is the total value of Kaldera's manufacturing deal with the American biotech?", "a": "EUR 120 million"},
    ("KALD", "Q4"): {"text": "The patent on Kaldera's best-selling specialty product, Dolcera, expires in June 2026, and the company expects generic competition from the second half of that year.",
                     "q": "When does Kaldera lose patent protection on its top-selling medicine?", "a": "June 2026"},
}

QA_TEMPLATES = [
    ("What is driving the change in gross margin?", "{cfo} answered that the main factors were product mix and input prices, and that the gross margin of {gross} percent was in line with the company's own plan."),
    ("How should we think about hiring for the rest of the year?", "{ceo} said the number of employees, {staff} at the end of the quarter, would change only modestly, with new roles concentrated in {seg0}."),
    ("Can you comment on capital expenditure?", "{cfo} said investments of {cur} {capex} million in the quarter were mostly in {seg1}, and that the full-year level would be similar to the run rate so far."),
    ("What are you seeing in demand?", "{ceo} described demand in {seg0} as steady and in {seg2} as harder to predict from one quarter to the next."),
]


def money(x: float) -> str:
    return f"{x:,.0f}"


def build() -> None:
    rng = random.Random(7)
    OUT.mkdir(exist_ok=True)
    for old in OUT.glob("*.md"):
        old.unlink()
    facts: list[dict] = []
    questions: list[dict] = []

    for c in COMPANIES:
        cur, word = c["currency"], c["sales_word"]
        state = dict(c["base"])
        prev_sales = None
        for qi, q in enumerate(QUARTERS):
            if qi:
                state["sales"] *= 1 + c["drift"]["sales"] + rng.uniform(-0.015, 0.015)
                state["gross"] += c["drift"]["gross"] + rng.uniform(-0.4, 0.4)
                state["opm"] += c["drift"]["opm"] + rng.uniform(-0.5, 0.5)
                state["staff"] += c["drift"]["staff"] + rng.randint(-10, 10)
                state["capex"] += c["drift"]["capex"] + rng.uniform(-3, 3)
            sales = round(state["sales"])
            gross = round(state["gross"], 1)
            opm = round(state["opm"], 1)
            staff = int(state["staff"])
            capex = round(state["capex"])
            op_profit = round(sales * opm / 100)
            shares = [0.5 + rng.uniform(-0.04, 0.04), 0.3 + rng.uniform(-0.03, 0.03)]
            seg_sales = [round(sales * shares[0]), round(sales * shares[1])]
            seg_sales.append(sales - sum(seg_sales))
            change = None if prev_sales is None else round((sales - prev_sales) / prev_sales * 100, 1)
            prev_sales = sales
            doc_id = f"{c['ticker']}-2025-{q}"
            event = EVENTS[(c["ticker"], q)]
            guide_low, guide_high = round(sales * 1.01), round(sales * 1.05)

            fmt = {"ceo": c["ceo"], "cfo": c["cfo"], "gross": gross, "staff": f"{staff:,}", "cur": cur, "capex": capex,
                   "seg0": c["segments"][0], "seg1": c["segments"][1], "seg2": c["segments"][2]}
            qa = [QA_TEMPLATES[(qi + k) % len(QA_TEMPLATES)] for k in range(2)]
            trend = "" if change is None else (
                f" Compared with the previous quarter, {word} {'rose' if change >= 0 else 'fell'} by {abs(change)} percent.")

            lines = [
                f"# {c['name']}: interim report, {QUARTER_NAME[q]} 2025",
                "",
                f"{c['name']} ({c['ticker']}) makes its money from {c['what']}. Amounts are in millions of {cur} unless stated otherwise.",
                "",
                "## Highlights",
                "",
                f"{word.capitalize()} for the {QUARTER_NAME[q]} amounted to {cur} {money(sales)} million.{trend} "
                f"Operating profit was {cur} {money(op_profit)} million, an operating margin of {opm} percent.",
                "",
                event["text"],
                "",
                "## Segment performance",
                "",
                f"{c['segments'][0]} contributed {cur} {money(seg_sales[0])} million of {word}, "
                f"{c['segments'][1]} contributed {cur} {money(seg_sales[1])} million and "
                f"{c['segments'][2]} contributed {cur} {money(seg_sales[2])} million.",
                "",
                f"{c['segments'][0]} remained the largest segment. Management noted that {c['segments'][2]} is the smallest "
                f"of the three and the one where results vary most between quarters.",
                "",
                "## Costs and margins",
                "",
                f"The gross margin was {gross} percent. The operating margin was {opm} percent. "
                f"The group had {staff:,} employees at the end of the quarter.",
                "",
                f"Investments in property, equipment and software came to {cur} {capex} million.",
                "",
                "## Outlook",
                "",
                f"For the next quarter the company expects {word} of between {cur} {money(guide_low)} million and "
                f"{cur} {money(guide_high)} million. The outlook assumes no major change in exchange rates.",
                "",
                "## Questions and answers",
                "",
            ]
            for question, answer in qa:
                lines += [f"An analyst asked: {question}", "", answer.format(**fmt), ""]
            (OUT / f"{doc_id}.md").write_text("\n".join(lines).rstrip() + "\n")

            facts.append({"doc_id": doc_id, "company": c["name"], "ticker": c["ticker"], "quarter": q, "currency": cur,
                          "sales_word": word, "sales": sales, "sales_change_pct": change, "operating_profit": op_profit,
                          "gross_margin": gross, "operating_margin": opm, "employees": staff, "capex": capex,
                          "segments": dict(zip(c["segments"], seg_sales)),
                          "guidance_low": guide_low, "guidance_high": guide_high, "event": event["text"]})

            short = c["name"].split()[0]
            qn = QUARTER_NAME[q]
            questions.append({"id": f"{doc_id}-event", "kind": "event", "question": event["q"], "answer": event["a"],
                              "doc_id": doc_id, "section": "Highlights"})
            # Same-vocabulary questions (keyword search should find these)...
            if qi % 2 == 0:
                questions.append({"id": f"{doc_id}-gm", "kind": "figure",
                                  "question": f"What was {short}'s gross margin in the {qn} of 2025?",
                                  "answer": f"{gross} percent", "doc_id": doc_id, "section": "Costs and margins"})
            # ...and different-vocabulary ones (it should not).
            else:
                questions.append({"id": f"{doc_id}-sales", "kind": "paraphrase",
                                  "question": f"How much did {short} sell in {q} 2025?",
                                  "answer": f"{cur} {money(sales)} million", "doc_id": doc_id, "section": "Highlights"})
            if q == "Q4":
                questions.append({"id": f"{doc_id}-staff", "kind": "paraphrase",
                                  "question": f"How big was {short}'s workforce at the end of 2025?",
                                  "answer": f"{staff:,}", "doc_id": doc_id, "section": "Costs and margins"})

    # Questions the corpus cannot answer, for the "I don't know" path.
    questions += [
        {"id": "none-1", "kind": "unanswerable", "question": "What was Nordholm's gross margin in the first quarter of 2024?", "answer": None, "doc_id": None, "section": None},
        {"id": "none-2", "kind": "unanswerable", "question": "Who is the chair of Brenna Retail's board?", "answer": None, "doc_id": None, "section": None},
        {"id": "none-3", "kind": "unanswerable", "question": "What is Vintra Software's share price?", "answer": None, "doc_id": None, "section": None},
    ]
    (OUT / "facts.json").write_text(json.dumps(facts, indent=1, ensure_ascii=False) + "\n")
    (OUT / "questions.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in questions))
    print(f"wrote {len(facts)} reports, {len(questions)} questions to {OUT}")


if __name__ == "__main__":
    build()
