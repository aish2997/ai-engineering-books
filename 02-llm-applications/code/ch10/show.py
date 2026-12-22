"""What verification caught, and what the user sees. `python -m ch10.show` from code/."""

from __future__ import annotations

from ch10.lexa import Outcome, ask_with_quotes, lexa_model, load_questions, verifier_pass
from ch10.verify import load_contract


def render(question: str, outcome: Outcome) -> str:
    """Plain-text version of the answer card in Lexa's interface."""
    lines = [f"Q: {question}"]
    if outcome.status == "not_found":
        lines.append("   No answer found in this contract. Lexa did not find a passage that answers this question.")
        lines.append("   This is not a statement that the contract is silent. Ask a lawyer to confirm.")
        return "\n".join(lines)
    label = "Answer" if outcome.status == "answered" else "UNVERIFIED DRAFT, needs review"
    lines.append(f"   {label}: {outcome.answer}")
    if outcome.status == "needs_review":
        lines.append(f"   Why it was held back: {outcome.note}")
    lines.append("   Source passages (checked word for word against the contract):")
    for check in outcome.quotes:
        lines.append(f'     clause {check.clause}: "{check.quote}"')
    return "\n".join(lines)


def main() -> None:
    contract, model = load_contract(), lexa_model()
    outcomes = {}
    print("Failed attempts caught by the code checks:\n")
    for q in load_questions():
        outcome = ask_with_quotes(model, contract, q.question)
        for n, problems in enumerate(outcome.failures, start=1):
            for problem in problems:
                print(f"{q.id} attempt {n}: {problem}")
        if outcome.failures:
            print(f"{q.id} result: {outcome.status} after {outcome.calls} calls\n")
        outcomes[q.id] = (q, verifier_pass(model, q.question, outcome))

    print("What the user sees:\n")
    for qid in ("Q02", "Q04", "Q14"):
        q, outcome = outcomes[qid]
        print(render(q.question, outcome) + "\n")


if __name__ == "__main__":
    main()
