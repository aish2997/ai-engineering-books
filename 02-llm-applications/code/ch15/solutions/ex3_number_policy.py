"""Exercise 3: deliver an answer whose only problem is an unsupported figure, flagged for review.

Run from code/:  python -m ch15.solutions.ex3_number_policy
"""

from __future__ import annotations

from ch15 import qa
from ch15.accounting import Ledger
from ch15.contract import Contract
from ch15.evaluate import load_questions, run_questions
from ch15.scripted import scripted
from ch15.simulated import LARGE, SMALL, SimClock, SimModel

flagged: list[str] = []


def lenient_ask(model: SimModel, contract: Contract, question: str, ledger: Ledger) -> qa.Answer:
    """Like qa.ask, but a figure the quotes do not contain is a warning, not a failure."""
    answer = qa.ask(model, contract, question, mode="selected", ledger=ledger)
    only_figures = answer.problems and all(p.startswith("the figure") for p in answer.problems)
    if answer.reason != "unverified" or not only_figures:
        return answer
    # Ask once more without the retry, to recover the text and the (verified) quotes.
    context = qa.build_context(contract, question, "selected")
    prompt = qa.prompts.load("qa", "v2")
    reply = model.chat([qa.user(prompt.render(selected=context.selected, question=question))], system=context.system)
    ledger.record(reply, "qa", prompt.id)
    citations, text = qa.parse_reply(reply.text)
    if qa.check_quotes(citations, context):
        return answer
    flagged.append(question)
    return qa.Answer(status="answered", text=text, citations=citations, problems=answer.problems, model=reply.model)


if __name__ == "__main__":
    ids = {case["question"]: case["id"] for case in load_questions()}
    for tier in (SMALL, LARGE):
        for label, strict in (("strict (abstain)", True), ("lenient (flag)", False)):
            flagged.clear()
            clock = SimClock()
            model = SimModel(scripted(tier.name.removeprefix("lexa-")), tier, clock)
            asker = (lambda c, q, l: qa.ask(model, c, q, mode="selected", ledger=l)) if strict else (lambda c, q, l: lenient_ask(model, c, q, l))
            r = run_questions(asker, clock)
            print(f"{tier.name:<12}{label:<18}correct {r.count('correct')}/25   wrong answers {r.ids('wrong answer')}   "
                  f"wrong abstentions {r.ids('wrong abstention')}   flagged for review {[ids[q] for q in flagged]}")
