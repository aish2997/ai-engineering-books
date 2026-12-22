"""The source of truth for Lexa's sample contract.

Everything here is invented for the book: the parties, the clauses and the
fees. It is an illustration of a document layout, not legal drafting.

`make_pdf.py` turns this into `data/halden-msa.pdf`. The parsers never see
this file; `quality_check.py` uses it as the answer key.
"""

from __future__ import annotations

DOC_ID = "MSA-2026-0417"
TITLE = "Master Services Agreement"
SUPPLIER = "Brightwater Systems Ltd"
CUSTOMER = "Halden Logistics AB"
EFFECTIVE = "1 March 2026"

HEADER = f"{TITLE} {DOC_ID}  |  {SUPPLIER} and {CUSTOMER}"
FOOTER = "Confidential. Brightwater Systems Ltd."

PREAMBLE = (
    f"This Master Services Agreement (the Agreement) is made on {EFFECTIVE} between {SUPPLIER} "
    f"(the Supplier) and {CUSTOMER} (the Customer)."
)

# (number, heading, [(clause number, text), ...])
SECTIONS: list[tuple[str, str, list[tuple[str, str]]]] = [
    ("1", "Definitions", [
        ("1.1", "Services means the hosted route-planning platform and the support services described in Schedule 1."),
        ("1.2", "Contract Year means each period of twelve months starting on the Effective Date or on an anniversary of it."),
    ]),
    ("2", "Services", [
        ("2.1", "The Supplier shall provide the Services to the Customer with reasonable skill and care."),
        ("2.2", "The Supplier may change the Services where the change does not materially reduce their functionality."),
        ("2.3", "The Customer shall give the Supplier the information and access reasonably needed for implementation."),
    ]),
    ("3", "Term", [
        ("3.1", "This Agreement starts on the Effective Date and continues for an initial term of three Contract Years."),
        ("3.2", "After the initial term the Agreement renews for successive periods of twelve months unless terminated under clause 8."),
    ]),
    ("4", "Fees and payment", [
        ("4.1", "The Customer shall pay the fees set out in Schedule 1."),
        ("4.2", "The Supplier shall invoice monthly in advance. Each invoice is payable within thirty (30) days of its date."),
        ("4.3", "Interest on overdue amounts accrues at 8 percent per year above the reference rate."),
    ]),
    ("5", "Service levels", [
        ("5.1", "The Supplier shall keep the platform available 99.5 percent of each calendar month, excluding planned maintenance."),
        ("5.2", "If availability falls below that level the Customer is entitled to a service credit of 5 percent of the monthly platform fee."),
    ]),
    ("6", "Confidentiality", [
        ("6.1", "Each party shall keep the other party's confidential information secret and use it only to perform this Agreement."),
        ("6.2", "The obligations in this clause continue for five years after termination."),
    ]),
    ("7", "Liability", [
        ("7.1", "Neither party is liable for loss of profit or for indirect or consequential loss."),
        ("7.2", "Each party's total liability in a Contract Year is limited to the fees paid or payable in that Contract Year, except under the indemnification in clause 7.3."),
        ("7.3", "The Supplier shall indemnify the Customer against third-party claims that the Services infringe intellectual property rights."),
    ]),
    ("8", "Termination", [
        ("8.1", "Either party may terminate this Agreement at the end of the initial term or of a renewal period by giving ninety (90) days' written notice."),
        ("8.2", "Either party may terminate immediately if the other commits a material breach and does not remedy it within thirty (30) days of notice."),
    ]),
    ("9", "Governing law", [
        ("9.1", "This Agreement is governed by the laws of Sweden. The courts of Stockholm have exclusive jurisdiction."),
    ]),
]

SCHEDULE_TITLE = "Schedule 1: Fees"
SCHEDULE_NOTE = "Monthly fees in EUR, by Contract Year. A blank cell means the service is not provided in that year."
FEE_HEADER = ["Service", "Year 1", "Year 2", "Year 3"]
# An empty string is an empty cell: Premium support starts in Year 2,
# and the implementation service ends after Year 1.
FEE_ROWS: list[list[str]] = [
    ["Platform licence", "6,500", "6,900", "7,300"],
    ["Standard support", "4,200", "4,450", "4,700"],
    ["Premium support", "", "9,800", "10,300"],
    ["Implementation service", "2,400", "", ""],
    ["Additional depot (each)", "350", "350", "375"],
]
# The footnote marker sits on this cell (row label, column label).
FOOTNOTE_CELL = ("Platform licence", "Year 1")
FOOTNOTE = "Fees exclude value added tax. From Year 2 the fees in this Schedule are the maximum the Supplier may charge."

CLAUSE_NUMBERS = [num for _, _, clauses in SECTIONS for num, _ in clauses]
SECTION_NUMBERS = [num for num, _, _ in SECTIONS]
