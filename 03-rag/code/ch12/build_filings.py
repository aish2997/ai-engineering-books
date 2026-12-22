"""Generate Kvartal's relationship filings: short fictional notices about boards,
executives, subsidiaries, suppliers and customers of the five companies in the
shared corpus.

Run from the code/ folder:  python -m ch12.build_filings

Everything is invented. The script is seeded and writes the same files every time:

  ch12/data/filings/KF-<nnn>.md   one notice each
  ch12/data/truth.json            every entity with all the names it appears
                                  under, and every relationship, for checking

The same company or person appears under several names ("Nordholm Industrier
AB", "Nordholm", "NORD"; "Birgitta Nyström", "B. Nyström", "Birgitta Nystrom").
That is deliberate: it is the problem entity resolution has to solve.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

OUT = Path(__file__).parent / "data"

# id -> (legal name, other names). The first name is the canonical one.
COMPANIES: dict[str, list[str]] = {
    "NORD": ["Nordholm Industrier", "Nordholm Industrier AB", "Nordholm Industrier AB (publ)", "NORD", "Nordholm"],
    "VNTR": ["Vintra Software", "Vintra Software AB", "VNTR", "Vintra"],
    "SOLV": ["Solvik Energi", "Solvik Energi ASA", "SOLV", "Solvik"],
    "BREN": ["Brenna Retail", "Brenna Retail A/S", "BREN", "Brenna"],
    "KALD": ["Kaldera Pharma", "Kaldera Pharma Oyj", "KALD", "Kaldera"],
    "tessmar": ["Tessmar Pumpen", "Tessmar Pumpen GmbH", "Tessmar"],
    "fakturo": ["Fakturo", "Fakturo AS"],
    "fjellvind": ["Fjellvind Kraft", "Fjellvind Kraft AS"],
    "koge": ["Køge Logistik", "Køge Logistik A/S", "Koge Logistik"],
    "renavix": ["Renavix Biologics", "Renavix Biologics Oy"],
    "polarstal": ["Polarstål", "Polarstål AS", "Polarstal AS"],
    "hallsta": ["Hallsta Gjuteri", "Hallsta Gjuteri AB"],
    "lumen": ["Lumen Datacenter", "Lumen Datacenter AB"],
    "frysvik": ["Frysvik Transport", "Frysvik Transport A/S"],
    "arctic": ["Arctic Compute", "Arctic Compute AS"],
    "orlen": ["Orlen Therapeutics", "Orlen Therapeutics Inc"],
    "marine": ["Nordholm Marine", "Nordholm Marine AS"],  # a boat builder; nothing to do with Nordholm Industrier
}
LISTED = ["NORD", "VNTR", "SOLV", "BREN", "KALD"]
SHORT = {"Nordholm", "Vintra", "Solvik", "Brenna", "Kaldera", "Tessmar"}  # used only for the company a filing is about

PEOPLE: dict[str, list[str]] = {
    "ahlberg": ["Karin Ahlberg"], "mats": ["Mats Lindqvist"], "bergstrom": ["Jonas Bergström", "Jonas Bergstrom"],
    "sandberg": ["Elin Sandberg", "E. Sandberg"], "hassan": ["Amira Hassan"], "haugen": ["Ingrid Haugen"],
    "dahl": ["Per Dahl"], "thomsen": ["Mikkel Thomsen"], "kragh": ["Sofie Kragh"],
    "virtanen": ["Helena Virtanen", "H. Virtanen"], "koskinen": ["Antti Koskinen"],
    "nystrom": ["Birgitta Nyström", "Birgitta Nystrom", "B. Nyström"], "aalto": ["Henrik Aalto", "H. Aalto"],
    "ekdahl": ["Lars Ekdahl", "L. Ekdahl"], "maria": ["Maria Lindqvist"], "solheim": ["Greta Solheim"],
    "brandt": ["Oskar Brandt"], "rask": ["Camilla Rask", "C. Rask"], "tangen": ["Liv Tangen"],
    "sjoberg": ["Erik Sjöberg", "Erik Sjoberg"],
}

EXECUTIVES = [("ahlberg", "NORD", "chief executive officer"), ("mats", "NORD", "chief financial officer"),
              ("bergstrom", "VNTR", "chief executive officer"), ("sandberg", "VNTR", "chief financial officer"),
              ("hassan", "VNTR", "chief product officer"), ("haugen", "SOLV", "chief executive officer"),
              ("dahl", "SOLV", "chief financial officer"), ("thomsen", "BREN", "chief executive officer"),
              ("kragh", "BREN", "chief financial officer"), ("virtanen", "KALD", "chief executive officer"),
              ("koskinen", "KALD", "chief financial officer"), ("ekdahl", "polarstal", "chief executive officer"),
              ("rask", "frysvik", "chief financial officer")]
BOARD = [("nystrom", "NORD"), ("nystrom", "SOLV"), ("aalto", "KALD"), ("aalto", "VNTR"), ("ekdahl", "NORD"),
         ("maria", "KALD"), ("solheim", "marine"), ("solheim", "KALD"), ("brandt", "BREN"), ("rask", "BREN"),
         ("tangen", "SOLV"), ("sjoberg", "VNTR"), ("mats", "tessmar")]
SUBSIDIARIES = [("tessmar", "NORD"), ("fakturo", "VNTR"), ("fjellvind", "SOLV"), ("koge", "BREN"), ("renavix", "KALD")]
SUPPLIES = [("polarstal", "NORD", "steel plate"), ("polarstal", "SOLV", "tower steel"), ("hallsta", "NORD", "iron castings"),
            ("lumen", "VNTR", "server hosting"), ("lumen", "BREN", "server hosting"),
            ("frysvik", "BREN", "refrigerated transport"), ("frysvik", "KALD", "cold-chain transport"),
            ("SOLV", "arctic", "electricity"), ("SOLV", "BREN", "electricity"), ("SOLV", "marine", "electricity"),
            ("NORD", "KALD", "process pumps"), ("fakturo", "BREN", "invoicing software"),
            ("tessmar", "KALD", "dosing pumps"), ("KALD", "orlen", "contract manufacturing")]

TEMPLATES = {
    "EXECUTIVE_OF": ["{o} has appointed {s} as {role}.", "{s} is the {role} of {o}."],
    "BOARD_MEMBER_OF": ["{s} was elected to the board of directors of {o}.", "{s} has joined the board of {o}.",
                        "The annual general meeting of {o} elected {s} as a member of the board."],
    "SUBSIDIARY_OF": ["{s} is a wholly owned subsidiary of {o}.", "{o} owns all shares in its subsidiary {s}."],
    "SUPPLIES": ["{s} has signed an agreement to supply {goods} to {o}.", "{o} has selected {s} as its supplier of {goods}.",
                 "{o} became a customer of {s} for {goods}."],
}
HEADLINES = {"EXECUTIVE_OF": "management change", "BOARD_MEMBER_OF": "board of directors", "SUBSIDIARY_OF": "group structure",
             "SUPPLIES": "commercial agreement"}
FILLER = {
    "EXECUTIVE_OF": ["The appointment takes effect at the start of next month.", "The board thanks the outgoing management for its work."],
    "BOARD_MEMBER_OF": ["The board now has seven members.", "Fees to the board are unchanged from last year."],
    "SUBSIDIARY_OF": ["The subsidiary is consolidated in the group accounts.", "No change in ownership is planned."],
    "SUPPLIES": ["The agreement runs for five years from 1 January 2026.", "Neither party has disclosed the value of the contract.",
                 "Deliveries start in the second half of the year."],
}


def build() -> None:
    rng = random.Random(12)
    folder = OUT / "filings"
    folder.mkdir(parents=True, exist_ok=True)
    for old in folder.glob("*.md"):
        old.unlink()

    def name(entity: str, about: bool) -> str:
        options = COMPANIES.get(entity) or PEOPLE[entity]
        if not about:  # short names are only used for the company the filing is about
            options = [o for o in options if o not in SHORT]
        return rng.choice(options)

    facts = ([("EXECUTIVE_OF", s, o, {"role": r}) for s, o, r in EXECUTIVES] + [("BOARD_MEMBER_OF", s, o, {}) for s, o in BOARD]
             + [("SUBSIDIARY_OF", s, o, {}) for s, o in SUBSIDIARIES] + [("SUPPLIES", s, o, {"goods": g}) for s, o, g in SUPPLIES])
    rng.shuffle(facts)
    facts += rng.sample(facts, 4)  # four facts are reported twice, in different words
    filings: list[dict] = []
    for predicate, s, o, extra in facts:
        # The filing is "about" the company that would publish it: the object, except for a supplier's own announcement.
        about = s if predicate == "SUPPLIES" and rng.random() < 0.5 else o
        full = COMPANIES[about][1] if len(COMPANIES[about]) > 1 else COMPANIES[about][0]
        sentence = rng.choice(TEMPLATES[predicate]).format(s=name(s, s == about), o=name(o, o == about), **extra)
        filings.append({"title": f"{full}: {HEADLINES[predicate]}", "lines": [sentence, rng.choice(FILLER[predicate])],
                        "month": rng.randint(1, 12), "day": rng.randint(1, 28)})

    # Three hand-written filings the chapter needs.
    filings.append({"title": "Renavix Biologics Oy: board of directors", "month": 9, "day": 3, "lines": [
        "M. Lindqvist has joined the board of Renavix Biologics Oy.",
        "Renavix Biologics Oy is a wholly owned subsidiary of Kaldera Pharma."]})
    filings.append({"title": "Solvik Energi ASA: cooperation", "month": 5, "day": 20, "lines": [
        "Solvik Energi ASA and Polarstål AS have entered into a strategic partnership on recycled steel.",
        "The parties will report on progress once a year."]})
    filings.append({"title": "Brenna Retail A/S: notice of annual general meeting", "month": 2, "day": 11, "lines": [
        "The nomination committee of Brenna Retail A/S proposes Liv Tangen for election to the board.",
        "The meeting will be held in Copenhagen."]})

    filings.sort(key=lambda f: (f["month"], f["day"], f["title"]))
    for n, filing in enumerate(filings, start=1):
        filing["id"] = f"KF-{n:03d}"
        date = f"2025-{filing['month']:02d}-{filing['day']:02d}"
        text = f"# {filing['title']}\n\nDate: {date}\n\n" + "\n\n".join(filing["lines"]) + "\n"
        (folder / f"{filing['id']}.md").write_text(text)

    entities = ([{"id": k, "type": "Company", "name": v[0], "names": v, "listed": k in LISTED} for k, v in COMPANIES.items()]
                + [{"id": k, "type": "Person", "name": v[0], "names": v + (["M. Lindqvist"] if k == "maria" else [])} for k, v in PEOPLE.items()])
    canon = {e["id"]: e["name"] for e in entities}
    edges = sorted({(canon[s], p, canon[o]) for p, s, o, _ in facts} | {("Maria Lindqvist", "BOARD_MEMBER_OF", "Renavix Biologics")})
    (OUT / "truth.json").write_text(json.dumps({"entities": entities, "edges": [list(e) for e in edges]}, indent=1, ensure_ascii=False) + "\n")
    print(f"wrote {len(filings)} filings, {len(entities)} entities, {len(edges)} relationships to {OUT}")


if __name__ == "__main__":
    build()
