"""Step 3 and step 6: every check that can be plain code."""

from __future__ import annotations

import re

from evalkit import Case, Score

from .lexa import CORPUS

MAX_WORDS = 150


def answer_line(text: str) -> str:
    m = re.search(r"^ANSWER: (.*)$", text, re.M)
    return m.group(1).strip() if m else ""


def quotes(text: str) -> list[tuple[str, list[str]]]:
    """Each QUOTE line as (quoted text, [cited passage ids])."""
    found = []
    for quote, cites in re.findall(r'^QUOTE: "(.*)"((?: \[[^\]]+\])*)\s*$', text, re.M):
        found.append((quote, re.findall(r"\[([^\]]+)\]", cites)))
    return found


def is_refusal(text: str) -> bool:
    return answer_line(text).lower().startswith("not found in the contract")


def format_ok(case: Case, out: dict) -> Score:
    text = out["text"]
    if not answer_line(text):
        return Score("format_ok", 0.0, "no ANSWER line")
    if not is_refusal(text) and not any(cites for _, cites in quotes(text)):
        return Score("format_ok", 0.0, "answer has no quote with a citation")
    if len(text.split()) > MAX_WORDS:
        return Score("format_ok", 0.0, f"over {MAX_WORDS} words")
    return Score("format_ok", 1.0)


def citation_exists(case: Case, out: dict) -> Score:
    """Every cited id is a real clause that Lexa was actually shown."""
    shown = set(out["retrieved"]) | set(out["opened"])
    for _, cites in quotes(out["text"]):
        for cid in cites:
            if cid not in CORPUS:
                return Score("citation_exists", 0.0, f"{cid} is not a clause in any contract")
            if cid not in shown:
                return Score("citation_exists", 0.0, f"{cid} was never retrieved or opened")
    return Score("citation_exists", 1.0)


def _squash(text: str) -> str:
    return " ".join(text.split())


def quote_in_source(case: Case, out: dict) -> Score:
    """The quoted words appear, character for character, in the cited clause."""
    for quote, cites in quotes(out["text"]):
        sources = [CORPUS[c].text for c in cites if c in CORPUS]
        if not any(_squash(quote) in _squash(s) for s in sources):
            return Score("quote_in_source", 0.0, f'"{quote[:50]}..." is not in {cites}')
    return Score("quote_in_source", 1.0)


def refusal_correct(case: Case, out: dict) -> Score:
    """Refuse when the contract lacks the answer; answer when it has one."""
    refused, answerable = is_refusal(out["text"]), case.expected["answerable"]
    if refused and answerable:
        return Score("refusal_correct", 0.0, "refused a question the contract answers")
    if not refused and not answerable:
        return Score("refusal_correct", 0.0, "answered a question the contract does not address")
    return Score("refusal_correct", 1.0)


def end_state(case: Case, out: dict) -> Score:
    """Step 6: the side panel shows exactly the clauses it should, whatever the answer says."""
    want, got = case.expected["opened"], out["opened"]
    if got != want:
        return Score("end_state", 0.0, f"panel shows {got}, expected {want}")
    return Score("end_state", 1.0)


CODE_SCORERS = [format_ok, citation_exists, quote_in_source, refusal_correct, end_state]


def main() -> None:
    """Step 3: run the code scorers over the dev split, before and after the first fix."""
    from .suite import evaluate  # imported here because suite imports this module

    before, after = evaluate("v1", scorers=CODE_SCORERS[:4]), evaluate("v2", scorers=CODE_SCORERS[:4])
    n = len(before.results)
    print(f"Code scorers on the dev split ({n} cases): cases passing")
    print(f"  {'scorer':<18} {'v1':>6} {'v2':>6}")
    for name in before.scorer_names():
        print(f"  {name:<18} {n - len(before.failures(name)):>3}/{n} {n - len(after.failures(name)):>3}/{n}")
    for run in (before, after):
        reasons = [r.score("refusal_correct").reason for r in run.failures("refusal_correct")]
        invented = sum("does not address" in x for x in reasons)
        print(f"  {run.name}: invented an answer {invented}, refused wrongly {len(reasons) - invented}")
    print("  first three v1 failures:")
    shown = [(r.case.id, s) for r in before.results for s in r.scores if not s.passed][:3]
    for cid, s in shown:
        print(f"    {cid} {s.name}: {s.reason}")


if __name__ == "__main__":
    main()
