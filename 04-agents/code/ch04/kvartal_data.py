"""Kvartal's data for chapter 4: four fictional companies, four quarters, a few filing passages.

Kvartal is the series' fictional product for searching earnings calls and
filings. Everything here is invented for the book.
"""

from __future__ import annotations

import re
from typing import Any

COMPANIES: dict[str, dict[str, str]] = {
    "NVK": {"name": "Nordvik Systems", "sector": "Industrial software"},
    "HLD": {"name": "Halden Foods", "sector": "Packaged food"},
    "BWE": {"name": "Brightwater Energy", "sector": "Renewable power"},
    "CST": {"name": "Castellan Retail", "sector": "Home goods retail"},
}

PERIODS = ["2025-Q4", "2026-Q1", "2026-Q2", "2026-Q3"]

UNITS = {"revenue": "USD million", "gross_margin": "percent", "operating_margin": "percent", "free_cash_flow": "USD million"}

# ticker -> metric -> one value per period, in the order of PERIODS
METRICS: dict[str, dict[str, list[float]]] = {
    "NVK": {"revenue": [412.0, 428.5, 441.2, 463.9], "gross_margin": [71.8, 72.4, 73.1, 70.6],
            "operating_margin": [18.2, 18.9, 19.4, 16.8], "free_cash_flow": [61.0, 48.3, 70.2, 52.7]},
    "HLD": {"revenue": [1280.4, 1195.0, 1242.6, 1301.8], "gross_margin": [31.2, 30.4, 29.1, 29.8],
            "operating_margin": [8.9, 8.1, 7.2, 7.9], "free_cash_flow": [88.5, 40.2, 65.9, 91.3]},
    "BWE": {"revenue": [236.7, 251.9, 298.4, 305.1], "gross_margin": [44.0, 45.2, 47.9, 48.3],
            "operating_margin": [12.5, 13.8, 17.1, 17.6], "free_cash_flow": [-35.2, -28.9, -12.4, 4.8]},
    "CST": {"revenue": [905.3, 742.8, 768.1, 781.5], "gross_margin": [38.6, 37.9, 36.2, 35.4],
            "operating_margin": [6.4, 3.1, 3.8, 3.3], "free_cash_flow": [120.4, -18.6, 22.0, 15.7]},
}

FILINGS: list[dict[str, str]] = [
    {"id": "NVK-2026Q3-call-02", "ticker": "NVK", "period": "2026-Q3", "source": "earnings call", "speaker": "CFO",
     "text": "Gross margin was 70.6 percent, down from 73.1 percent last quarter. Almost all of the decline comes from the migration of our hosted customers to the new cloud region, where we are running two environments in parallel. We expect the duplicate hosting cost to end in the first quarter of 2027."},
    {"id": "NVK-2026Q3-call-05", "ticker": "NVK", "period": "2026-Q3", "source": "earnings call", "speaker": "CEO",
     "text": "Subscription revenue grew 14 percent year on year and now makes up 81 percent of revenue. Net revenue retention was 112 percent. We signed our largest contract to date with a European rail operator."},
    {"id": "NVK-2026Q3-10q-11", "ticker": "NVK", "period": "2026-Q3", "source": "10-Q", "speaker": "",
     "text": "Cost of revenue increased by $18.4 million compared with the prior quarter, primarily due to third-party hosting fees incurred during the data centre migration and, to a lesser extent, higher support headcount."},
    {"id": "NVK-2026Q2-call-03", "ticker": "NVK", "period": "2026-Q2", "source": "earnings call", "speaker": "CFO",
     "text": "Gross margin reached 73.1 percent, a record for the company, helped by the retirement of two legacy data centres. We are guiding to a temporary step down in the second half as the cloud migration begins."},
    {"id": "HLD-2026Q3-call-01", "ticker": "HLD", "period": "2026-Q3", "source": "earnings call", "speaker": "CEO",
     "text": "Volumes returned to growth in the third quarter after two quarters of decline. The price increases we took in the spring have now fully flowed through, and private-label competition in the frozen category eased."},
    {"id": "HLD-2026Q3-call-04", "ticker": "HLD", "period": "2026-Q3", "source": "earnings call", "speaker": "CFO",
     "text": "Gross margin improved 70 basis points sequentially to 29.8 percent. Cocoa and edible oil costs remain well above last year, and we have hedged roughly 60 percent of our 2027 cocoa requirement."},
    {"id": "HLD-2026Q2-10q-07", "ticker": "HLD", "period": "2026-Q2", "source": "10-Q", "speaker": "",
     "text": "Gross margin decreased to 29.1 percent from 30.4 percent in the prior quarter, reflecting higher input costs for cocoa, edible oils and packaging that were only partly offset by pricing."},
    {"id": "BWE-2026Q3-call-02", "ticker": "BWE", "period": "2026-Q3", "source": "earnings call", "speaker": "CFO",
     "text": "Free cash flow was positive for the first time, at $4.8 million, as the two wind farms commissioned in the spring contributed a full quarter of generation and capital expenditure fell."},
    {"id": "BWE-2026Q3-call-06", "ticker": "BWE", "period": "2026-Q3", "source": "earnings call", "speaker": "CEO",
     "text": "Grid connection delays remain our largest risk. Three solar projects totalling 240 megawatts are built but waiting for connection dates, which the operator now expects in the second half of 2027."},
    {"id": "BWE-2026Q2-10q-09", "ticker": "BWE", "period": "2026-Q2", "source": "10-Q", "speaker": "",
     "text": "Revenue increased 18 percent sequentially to $298.4 million, driven by the commissioning of the Halsnes and Varde wind farms and by higher realised power prices under new long-term supply contracts."},
    {"id": "CST-2026Q3-call-03", "ticker": "CST", "period": "2026-Q3", "source": "earnings call", "speaker": "CFO",
     "text": "Gross margin fell to 35.4 percent. We took deeper markdowns than planned to clear outdoor furniture inventory, and freight costs on the Asia routes rose again in the quarter."},
    {"id": "CST-2026Q3-call-07", "ticker": "CST", "period": "2026-Q3", "source": "earnings call", "speaker": "CEO",
     "text": "We closed 11 underperforming stores in the quarter and will close a further 9 by year end. Online sales were 31 percent of revenue, up from 27 percent a year ago."},
    {"id": "CST-2026Q1-10q-04", "ticker": "CST", "period": "2026-Q1", "source": "10-Q", "speaker": "",
     "text": "Free cash flow was negative $18.6 million in the quarter, reflecting the seasonal build of inventory ahead of the spring season and the timing of supplier payments."},
]

_WORD = re.compile(r"[a-z0-9]+")
_STOP = {"the", "a", "an", "of", "to", "in", "and", "for", "was", "is", "what", "did", "say", "about", "why", "how"}


def _words(text: str) -> set[str]:
    return {w for w in _WORD.findall(text.lower()) if w not in _STOP}


def search(query: str, ticker: str | None = None, period: str | None = None, limit: int = 3) -> list[dict[str, Any]]:
    """Keyword search: rank passages by how many query words they contain. A real system would use the retrieval from Book 3."""
    wanted = _words(query)
    scored = []
    for f in FILINGS:
        if (ticker and f["ticker"] != ticker) or (period and f["period"] != period):
            continue
        score = len(wanted & _words(f["text"]))
        if score:
            scored.append((score, f))
    scored.sort(key=lambda row: (-row[0], row[1]["id"]))
    return [{"filing_id": f["id"], "ticker": f["ticker"], "period": f["period"], "source": f["source"],
             "speaker": f["speaker"] or None, "text": f["text"]} for _, f in scored[:limit]]


def metric(ticker: str, name: str, period: str) -> dict[str, Any]:
    """One number. Raises ValueError with a message that says what would have worked."""
    if ticker not in COMPANIES:
        raise ValueError(f"unknown ticker {ticker!r}; Kvartal covers {', '.join(COMPANIES)}")
    if period not in PERIODS:
        raise ValueError(f"no data for period {period!r}; available periods are {', '.join(PERIODS)}")
    return {"ticker": ticker, "company": COMPANIES[ticker]["name"], "metric": name, "period": period,
            "value": METRICS[ticker][name][PERIODS.index(period)], "unit": UNITS[name]}
