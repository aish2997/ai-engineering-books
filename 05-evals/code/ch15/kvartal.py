"""Kvartal: question answering over earnings-call excerpts, with a scripted model.

The scripted model has deliberate flaws that depend on the system prompt, so
that two prompts produce two different sets of failures on the same cases.

Run `python -m ch15.kvartal` to regenerate the data files (fixed seed).
"""

from __future__ import annotations

import random
import re
from pathlib import Path
from typing import Callable

from common import ScriptedModel, get_model
from evalkit import Case, RunResult, Score, load_cases, run_eval, save_cases

DATA = Path(__file__).parent / "data"

PROMPT_V1 = "Answer the question using only the excerpts. Give the figure with its unit."
PROMPT_V2 = PROMPT_V1 + (
    " When the excerpts contain both a reported and an adjusted figure, use the reported figure"
    " unless the question asks for the adjusted one."
)
PROMPT_V3 = PROMPT_V2 + " For questions about guidance or expectations, use the figure the company expects."

FIGURE = re.compile(r"EUR \d+ million|\d+(?:\.\d)?%")


def answer(prompt: str, system: str, rng: random.Random | None = None) -> str:
    """What the scripted model replies. `rng` switches on run-to-run variation."""
    excerpts, question = prompt.split("\n\nQuestion: ")
    lines = [line for line in excerpts.splitlines()[1:] if FIGURE.search(line)]
    q = question.lower()
    prefers_reported = "use the reported figure" in system
    if "grow" in q:
        stated = [line for line in lines if "%" in line]
        if stated:
            pick = FIGURE.search(stated[0])[0]
        else:  # needs arithmetic on two figures; the model usually just quotes the first
            now, before = (int(n) for n in re.findall(r"EUR (\d+) million", lines[0]))
            computes = rng is not None and rng.random() < 0.5
            pick = f"{100 * (now - before) / before:.1f}%" if computes else f"EUR {now} million"
    elif "expect" in q:
        reported = [line for line in lines if "reported" in line.lower()]
        expected = [line for line in lines if "expects" in line]
        distracted = prefers_reported and reported and "guidance" not in system
        pick = FIGURE.search((reported if distracted else expected)[0])[0]
    else:
        metric = "operating profit" if "operating profit" in q else "revenue" if "revenue" in q else "cash flow"
        matching = [line for line in lines if metric in line.lower()]
        reported = [line for line in matching if "reported" in line.lower()]
        pick = FIGURE.search((reported if prefers_reported and reported else matching)[0])[0]
    if rng is not None and rng.random() < 0.03:  # an occasional unrelated slip
        return "The excerpts do not state this."
    return f"The answer is {pick}."


def make_task(system: str, noise_seed: int | None = None) -> Callable[[dict], str]:
    """The system under test: build the prompt, call the model, return its text."""
    rng = random.Random(noise_seed) if noise_seed is not None else None
    model = get_model(ScriptedModel(lambda prompt, sys: answer(prompt, sys, rng), name="kvartal-scripted"))

    def task(item: dict) -> str:
        prompt = "Excerpts:\n" + "\n".join(item["excerpts"]) + f"\n\nQuestion: {item['question']}"
        return model.complete(prompt, system=system).text

    return task


def correct(case: Case, output: str) -> Score:
    """Pass when the expected figure appears in the answer (and is not part of a longer number)."""
    ok = re.search(r"(?<![\d.])" + re.escape(case.expected), output) is not None
    return Score("correct", 1.0 if ok else 0.0, "" if ok else f"expected {case.expected!r}, got {output!r}")


def run_prompt(name: str, system: str, cases: list[Case], noise_seed: int | None = None) -> RunResult:
    return run_eval(name, make_task(system, noise_seed), cases, [correct])


# ---- data ------------------------------------------------------------------

COMPANIES = ["Nordvik Energi", "Halden Foods", "Tessel Logistics", "Brava Retail", "Orrin Semiconductors",
             "Lumen Health", "Castell Bank", "Aster Software", "Fjordline Shipping", "Mareno Cement"]
QUARTERS = ["Q1 2025", "Q2 2025", "Q3 2025", "Q4 2025", "Q1 2026", "Q2 2026"]
COLOUR = ["Management described demand as stable across regions.", "The CFO noted continued cost discipline.",
          "Headcount was broadly flat in the quarter.", "The board proposed an unchanged dividend.",
          "Order intake was in line with the prior quarter.", "Net debt fell slightly during the period."]


def _case(rng: random.Random, kind: str, hard: bool) -> Case:
    company, quarter = rng.choice(COMPANIES), rng.choice(QUARTERS)
    a, b = rng.randint(120, 980), rng.randint(20, 95)
    colour = rng.sample(COLOUR, 2)
    if kind == "figure":
        metric = rng.choice(["revenue", "cash flow"])
        label = "Revenue" if metric == "revenue" else "Operating cash flow"
        question = f"What was {company}'s {metric if metric == 'revenue' else 'operating cash flow'} in {quarter}?"
        lines, expected = [f"{label} for {quarter} was EUR {a} million."], f"EUR {a} million"
    elif kind == "adjusted":
        question = f"What was {company}'s operating profit in {quarter}?"
        rep = f"Reported operating profit for {quarter} was EUR {b} million."
        adj = f"Adjusted operating profit, excluding restructuring costs, was EUR {b + rng.randint(4, 15)} million."
        lines, expected = ([adj, rep] if hard else [rep, adj]), f"EUR {b} million"
    elif kind == "guidance":
        question = f"What revenue does {company} expect for next quarter?"
        lines = [f"For next quarter the company expects revenue of EUR {a + rng.randint(5, 40)} million."]
        expected = FIGURE.search(lines[0])[0]
        if hard:
            lines.insert(0, f"Reported revenue for {quarter} was EUR {a} million.")
    else:  # calculation
        question = f"By how much did {company}'s revenue grow year over year in {quarter}?"
        before = a - rng.randint(8, 60)
        growth = f"{100 * (a - before) / before:.1f}%"
        if hard:
            lines = [f"Revenue for {quarter} was EUR {a} million, compared with EUR {before} million a year earlier."]
        else:
            lines = [f"Revenue for {quarter} grew {growth} year over year."]
        expected = growth
    excerpts = [colour[0], *lines, colour[1]]
    return Case("", {"question": question, "excerpts": excerpts}, expected, [kind], {"company": company})


def build(seed: int = 15) -> tuple[list[Case], list[Case]]:
    """The 150-case eval set, and 100 extra guidance cases written later."""
    rng = random.Random(seed)
    plan = [("figure", False)] * 76 + [("adjusted", True)] * 11 + [("adjusted", False)] * 13 \
        + [("guidance", True)] * 6 + [("guidance", False)] * 14 \
        + [("calculation", True)] * 16 + [("calculation", False)] * 14
    cases = [_case(rng, kind, hard) for kind, hard in plan]
    rng.shuffle(cases)
    for i, case in enumerate(cases, 1):
        case.id = f"k-{i:03d}"
    extra = [_case(rng, "guidance", rng.random() < 0.3) for _ in range(100)]
    for i, case in enumerate(extra, 1):
        case.id = f"g-{i:03d}"
    return cases, extra


def load() -> tuple[list[Case], list[Case]]:
    return load_cases(DATA / "kvartal_150.jsonl"), load_cases(DATA / "kvartal_guidance_extra.jsonl")


if __name__ == "__main__":
    DATA.mkdir(exist_ok=True)
    cases, extra = build()
    save_cases(cases, DATA / "kvartal_150.jsonl")
    save_cases(extra, DATA / "kvartal_guidance_extra.jsonl")
    print(f"wrote {len(cases)} cases and {len(extra)} extra guidance cases")
