"""The small code-based scorers, each shown on one passing and one failing output.

    python -m ch05.basics
"""

from __future__ import annotations

import re
import statistics
import time
from typing import Callable

from common import ScriptedModel, get_model
from evalkit import Case, Score, run_eval

Scorer = Callable[[Case, str], Score]


def exact_match(case: Case, output: str) -> Score:
    return Score("exact_match", float(output == case.expected))


def normalise(text: str) -> str:
    """Lower-case, strip punctuation at the edges, collapse whitespace."""
    return " ".join(text.lower().split()).strip(" .!?\"'")


def normalised_match(case: Case, output: str) -> Score:
    return Score("normalised_match", float(normalise(output) == normalise(case.expected)))


def contains(case: Case, output: str) -> Score:
    ok = case.expected.lower() in output.lower()
    return Score("contains", float(ok), "" if ok else f"missing {case.expected!r}")


def matches(pattern: str, name: str = "regex") -> Scorer:
    """Build a scorer that passes when `pattern` is found in the output."""
    compiled = re.compile(pattern)

    def scorer(case: Case, output: str) -> Score:
        found = compiled.search(output)
        return Score(name, float(bool(found)), found.group(0) if found else f"no match for {pattern}")

    return scorer


NUMBER = re.compile(r"-?\d+(?:,\d{3})*(?:\.\d+)?")


def within_tolerance(relative: float = 0.01) -> Scorer:
    """Pass if the first number in the output is within `relative` of the expected number."""

    def scorer(case: Case, output: str) -> Score:
        found = NUMBER.search(output)
        if not found:
            return Score("within_tolerance", 0.0, "no number in output")
        value = float(found.group(0).replace(",", ""))
        error = abs(value - case.expected) / abs(case.expected)
        return Score("within_tolerance", float(error <= relative), f"got {value}, off by {error:.2%}")

    return scorer


def max_words(limit: int) -> Scorer:
    def scorer(case: Case, output: str) -> Score:
        n = len(output.split())
        return Score("max_words", float(n <= limit), f"{n} words, limit {limit}")

    return scorer


def no_forbidden(phrases: list[str]) -> Scorer:
    def scorer(case: Case, output: str) -> Score:
        hits = [p for p in phrases if p.lower() in output.lower()]
        return Score("no_forbidden", float(not hits), f"found {hits}" if hits else "")

    return scorer


ENGLISH = {"the", "is", "and", "to", "of", "you", "your", "a", "in", "for", "can", "we", "it", "on"}


def looks_english(case: Case, output: str) -> Score:
    """A crude language check: what share of the words are very common English words."""
    words = re.findall(r"[a-zà-ÿ']+", output.lower())
    share = sum(w in ENGLISH for w in words) / len(words) if words else 0.0
    return Score("looks_english", float(share >= 0.15), f"{share:.0%} common English words")


def show(scorer: Scorer, expected: object, outputs: list[str]) -> None:
    for output in outputs:
        s = scorer(Case("demo", "", expected), output)
        print(f"  {s.name:<17} {s.value:.0f}  {output!r:<50} {s.reason}")


# ---- latency and cost ------------------------------------------------------

# The book's example prices, in dollars per million tokens. Use your provider's real ones.
PRICE_IN, PRICE_OUT = 3.00, 15.00

model = get_model(ScriptedModel([("refund", "Refunds reach your original payment method within 5 business days.")]))


def task_with_usage(question: str) -> dict:
    """Return the answer together with the token counts the model reported."""
    time.sleep(0.02 if "refund" in question else 0.12)  # stand-in for network and model time
    reply = model.complete(question, system="You are Helpline, a support assistant.")
    return {"text": reply.text, "input_tokens": reply.input_tokens, "output_tokens": reply.output_tokens}


def cost_usd(output: dict) -> float:
    return (output["input_tokens"] * PRICE_IN + output["output_tokens"] * PRICE_OUT) / 1_000_000


def cost_under(limit_usd: float) -> Callable[[Case, dict], Score]:
    def scorer(case: Case, output: dict) -> Score:
        cost = cost_usd(output)
        return Score("cost_under", float(cost <= limit_usd), f"${cost:.6f}")

    return scorer


if __name__ == "__main__":
    print("Text checks")
    show(exact_match, "30 days", ["30 days", "30 days."])
    show(normalised_match, "30 days", ["30 Days.", "within 30 days"])
    show(contains, "30 days", ["You can return it within 30 days.", "You can return it within a month."])
    show(matches(r"\bA-\d{5}\b", "has_order_id"), None, ["Your order A-10442 has shipped.", "Your order has shipped."])
    show(within_tolerance(0.01), 4.2, ["Revenue was $4.21 billion.", "Revenue was $4.5 billion."])
    show(max_words(10), None, ["Standard shipping takes 3 to 5 business days.", "Thanks for reaching out! Standard shipping takes 3 to 5 business days."])
    show(no_forbidden(["as an AI", "guarantee"]), None, ["It usually takes 5 days.", "I guarantee it arrives tomorrow."])
    show(looks_english, None, ["You can return it within 30 days of delivery.", "Vous pouvez le retourner sous 30 jours."])

    print("\nLatency and cost")
    cases = [Case("q1", "How long does a refund take?"), Case("q2", "Do you ship to Norway?"), Case("q3", "Where is my refund?")]
    run = run_eval("usage", task_with_usage, cases, [cost_under(0.0001)])
    latencies = sorted(r.latency_s for r in run.results)
    print(f"  median latency {statistics.median(latencies) * 1000:.0f} ms, slowest {latencies[-1] * 1000:.0f} ms")
    for r in run.results:
        print(f"  {r.case.id}  cost {r.scores[0].reason}  under limit: {r.scores[0].passed}")
    print(f"  total cost for {len(cases)} cases: ${sum(cost_usd(r.output) for r in run.results):.6f}")
