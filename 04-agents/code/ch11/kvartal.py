"""Kvartal's world for chapter 11: four companies, three interim reports each.

The companies and every figure are invented. Each report is a page of prose
in the style of a quarterly filing: the numbers an analyst wants sit among
boilerplate, segment notes and outlook text, as they do in real filings.
"""

from __future__ import annotations

from agentkit import Tool, ToolError, tool

# company -> sector, then one tuple per quarter of 2026:
# (revenue SEK m, gross margin %, operating margin %, management's explanation of the margin, other news)
COMPANIES: dict[str, dict] = {
    "Nordholm Industrier": {
        "ticker": "NORD", "sector": "industrial pumps and valves",
        "quarters": [
            (2140, 34.1, 11.2, "steel and casting prices stayed high and price increases had not yet reached customers on long contracts",
             "Order intake rose 6% on demand from district-heating projects in Finland and Poland."),
            (2215, 35.0, 11.9, "the January price list took effect on roughly half of the order book",
             "The Gdansk service centre opened in May with 40 employees."),
            (2190, 36.4, 12.8, "the price increases now cover the full order book and steel costs fell 8% from the first quarter",
             "The board approved SEK 180 m for a second machining line in Västerås."),
        ],
    },
    "Fjellvik Software": {
        "ticker": "FJEL", "sector": "accounting software for small businesses",
        "quarters": [
            (612, 78.3, 18.4, "hosting costs were stable and subscription revenue made up 91% of sales",
             "Paying customers reached 148,000, up 9% from a year earlier."),
            (641, 76.9, 16.1, "the move of the Norwegian customer base to a second cloud region meant paying for two environments in parallel",
             "The payroll module launched in Denmark in April."),
            (655, 74.2, 13.0, "the parallel cloud environments ran for the whole quarter and the new AI bookkeeping assistant added inference costs of SEK 14 m",
             "Churn was 1.1% a month, unchanged from the second quarter."),
        ],
    },
    "Arvika Retail": {
        "ticker": "ARVI", "sector": "grocery stores in mid-sized towns",
        "quarters": [
            (5320, 24.6, 3.1, "a higher share of sales came from discounted own-label staples during the January price campaign",
             "Two stores opened, in Karlstad and Borlänge, bringing the total to 214."),
            (5505, 24.8, 3.4, "the product mix was broadly unchanged and waste in fresh produce fell slightly",
             "Online orders were 6.2% of sales, up from 5.4% a year earlier."),
            (5610, 24.5, 3.2, "supplier price rises on dairy and coffee were passed on with a delay of about six weeks",
             "The loyalty programme passed 1.3 million members."),
        ],
    },
    "Saltö Energi": {
        "ticker": "SALT", "sector": "wind and hydro power generation",
        "quarters": [
            (1480, 41.2, 22.5, "spot electricity prices in price area SE3 averaged EUR 61 per MWh in a cold, still winter",
             "The Hällberget wind farm (72 MW) entered commercial operation in February."),
            (1105, 33.7, 14.0, "spot prices fell to EUR 38 per MWh while grid fees and maintenance are largely fixed",
             "Planned maintenance took the Storforsen hydro plant offline for three weeks."),
            (990, 29.5, 9.6, "a wet, windy summer pushed spot prices down to EUR 29 per MWh and only 35% of output was hedged",
             "The company signed a ten-year power purchase agreement with a data-centre operator, starting 2027."),
        ],
    },
}

QUARTER_END = ["31 March", "30 June", "30 September"]

BOILERPLATE = (
    "This interim report has been prepared in accordance with IAS 34 Interim Financial Reporting and the Swedish Annual Accounts Act. "
    "The accounting policies are unchanged from the most recent annual report. The report has not been reviewed by the company's auditors. "
    "Forward-looking statements reflect management's current view and are subject to risks described in the annual report, including "
    "currency movements, interest rates, regulatory changes and the availability of key personnel."
)


def filing_id(ticker: str, quarter: int) -> str:
    return f"{ticker}-2026-Q{quarter}"


def _text(name: str, quarter: int) -> str:
    company = COMPANIES[name]
    revenue, gross, operating, reason, news = company["quarters"][quarter - 1]
    cash = round(revenue * 0.11)
    return (
        f"{name} AB (publ) - Interim report, January-{QUARTER_END[quarter - 1].split()[1]} 2026 (Q{quarter})\n"
        f"Business: {company['sector']}.\n\n"
        f"Quarter in brief. Net sales for the quarter ended {QUARTER_END[quarter - 1]} 2026 were SEK {revenue:,} m. "
        f"Gross margin was {gross}%. Operating margin was {operating}%. "
        f"Cash flow from operating activities was SEK {cash:,} m. {news}\n\n"
        f"Comment from the CEO. On gross margin, {reason}. "
        "We continue to follow our plan and keep a close eye on costs.\n\n"
        f"Outlook. The board does not publish a numerical forecast. Market conditions in {company['sector']} are expected to remain "
        "broadly similar in the coming quarter.\n\n"
        f"Accounting policies and risks. {BOILERPLATE}"
    )


FILINGS: dict[str, str] = {
    filing_id(c["ticker"], q): _text(name, q) for name, c in COMPANIES.items() for q in (1, 2, 3)
}


def _company(name: str) -> str:
    for known in COMPANIES:
        if name.strip().lower() in (known.lower(), COMPANIES[known]["ticker"].lower(), known.split()[0].lower()):
            return known
    raise ToolError(f"no company called {name!r}; companies are: {', '.join(COMPANIES)}")


def list_filings(company: str) -> list[dict]:
    """List the filings Kvartal holds for one company: id, period and title."""
    name = _company(company)
    ticker = COMPANIES[name]["ticker"]
    return [{"id": filing_id(ticker, q), "period": f"2026 Q{q}", "title": f"{name} interim report Q{q} 2026"} for q in (1, 2, 3)]


def read_filing(filing_id: str) -> str:
    """Read the full text of one filing by its id, for example NORD-2026-Q3."""
    if filing_id not in FILINGS:
        raise ToolError(f"no filing with id {filing_id!r}; use list_filings to get valid ids")
    return FILINGS[filing_id]


def filing_tools() -> list[Tool]:
    return [tool(list_filings), tool(read_filing)]


QUESTION = (
    "How did gross margin move from Q1 to Q3 2026 at Nordholm Industrier, Fjellvik Software, Arvika Retail and Saltö Energi, "
    "and what reason did each management give? Rank the four from most improved to most deteriorated."
)
