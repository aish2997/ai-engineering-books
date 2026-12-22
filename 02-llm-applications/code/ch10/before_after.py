"""The same 15 questions through each version. `python -m ch10.before_after` from code/."""

from __future__ import annotations

from collections import Counter

from ch10.lexa import GROUNDED, NAIVE, Outcome, Question, ask_plain, ask_with_quotes, lexa_model, load_questions, verifier_pass
from ch10.verify import load_contract

COLUMNS = ["correct", "unsupported", "abstained_rightly", "abstained_wrongly", "needs_review"]


def grade(question: Question, outcome: Outcome) -> str:
    """Compare what the user would see with the labels a lawyer wrote for the question."""
    if outcome.status == "needs_review":
        return "needs_review"
    if outcome.status == "not_found":
        return "abstained_wrongly" if question.answerable else "abstained_rightly"
    if not question.answerable:
        return "unsupported"  # an answer to a question the contract cannot answer
    ok = all(s in outcome.answer for s in question.must_include) and not any(s in outcome.answer for s in question.must_not_include)
    return "correct" if ok else "unsupported"


def run_all() -> dict[str, list[tuple[Question, Outcome, str]]]:
    contract, questions, model = load_contract(), load_questions(), lexa_model()
    versions = {
        "1 naive": lambda q: ask_plain(model, NAIVE, contract, q.question),
        "2 grounded prompt": lambda q: ask_plain(model, GROUNDED, contract, q.question),
        "3 quotes + code checks": lambda q: ask_with_quotes(model, contract, q.question),
        "4 ... + verifier call": lambda q: verifier_pass(model, q.question, ask_with_quotes(model, contract, q.question)),
    }
    table = {}
    for name, ask in versions.items():
        rows = []
        for question in questions:
            outcome = ask(question)
            rows.append((question, outcome, grade(question, outcome)))
        table[name] = rows
    return table


def main() -> None:
    table = run_all()
    questions = load_questions()
    answerable = sum(q.answerable for q in questions)
    print(f"{len(questions)} questions: {answerable} the contract answers, {len(questions) - answerable} it does not\n")
    print(f"{'version':<24}{'correct':>8}{'unsupported':>12}{'abstained':>10}{'abstained':>10}{'needs':>7}{'model':>7}")
    print(f"{'':<24}{'':>8}{'shown':>12}{'rightly':>10}{'wrongly':>10}{'review':>7}{'calls':>7}")
    for name, rows in table.items():
        counts = Counter(g for _, _, g in rows)
        calls = sum(o.calls for _, o, _ in rows)
        print(f"{name:<24}" + "".join(f"{counts[c]:>{w}}" for c, w in zip(COLUMNS, (8, 12, 10, 10, 7))) + f"{calls:>7}")
    print()
    for name, rows in table.items():
        unsupported = [q.id for q, _, g in rows if g == "unsupported"]
        rate = len(unsupported) / len(rows)
        print(f"{name:<24} unsupported-claim rate {len(unsupported)}/{len(rows)} = {rate:.0%}   {', '.join(unsupported)}")


if __name__ == "__main__":
    main()
