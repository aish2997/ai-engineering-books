"""Before trusting a fallback model, run the same test set through it with the same prompt.

Run from code/:  python -m ch14.fallback_check
The fallback's two flaws are scripted, to show the kind of difference the check finds.
"""
from __future__ import annotations

from ch14.helpline import POLICY_ANSWERS, QUESTIONS, SYSTEM, scripted_helpline
from common.llm import ScriptedModel, get_model

EXPECTED = ["5 business days", "15%", "$14.99", "free on orders over $50", "not covered", "processing", "15%", "contact support"]

_fallback_rules = [
    ("refund", "**Refunds**\n\n- Refunds arrive within 5 business days."),  # other formatting
    ("warranty", "Yes, the 12-month warranty covers your laptop screen."),  # ignores the exclusion
] + POLICY_ANSWERS


def main() -> None:
    models = {
        "primary": get_model(scripted_helpline("primary")),
        "fallback": ScriptedModel(_fallback_rules, default="Please contact support with your order number.", name="fallback"),
    }
    for name, model in models.items():
        failures = []
        for question, expected in zip(QUESTIONS, EXPECTED):
            text = model.complete(question, system=SYSTEM).text
            if expected not in text or "**" in text:  # the chat widget shows raw text, so Markdown is a defect
                failures.append((question, text))
        print(f"{name}: {len(QUESTIONS) - len(failures)}/{len(QUESTIONS)} pass")
        for question, text in failures:
            print(f"   FAIL {question!r} -> {text!r}")


if __name__ == "__main__":
    main()
