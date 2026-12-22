"""Three more workflow patterns, each in a few lines. (Prompt chaining is
job2_workflow.py and routing is route.py.)

Run from the code/ folder:  python -m ch01.patterns
"""

import json
from concurrent.futures import ThreadPoolExecutor

from common import Message, ScriptedModel, get_model, user

POLICY_CHECK = "Does the draft reply contradict the returns policy? Reply PASS or FAIL: reason."
TONE_CHECK = "Is the draft reply polite and free of blame? Reply PASS or FAIL: reason."
SPLIT = 'Split the customer message into separate requests. Reply with a JSON list of strings.'
WORKER = "Answer this one customer request in one sentence, using the shop policy."
COMBINE = "Combine the answers into one reply."
DRAFT = "Draft a reply to the customer."
REVISE = "Revise the draft to fix the reviewer's feedback."


def parallel_checks(model, draft: str) -> dict[str, str]:
    """Parallelisation: independent calls on the same input, run at the same time."""
    checks = {"policy": POLICY_CHECK, "tone": TONE_CHECK}
    with ThreadPoolExecutor() as pool:
        futures = {name: pool.submit(model.chat, [user(draft)], system) for name, system in checks.items()}
    return {name: f.result().text for name, f in futures.items()}


def orchestrator_workers(model, message: str) -> str:
    """Orchestrator-workers: one call decides the sub-tasks, one call per sub-task, one call to combine."""
    subtasks = json.loads(model.chat([user(message)], system=SPLIT).text)
    answers = [model.chat([user(task)], system=WORKER).text for task in subtasks]
    return model.chat([user("\n".join(answers))], system=COMBINE).text


def evaluator_optimiser(model, message: str, max_rounds: int = 3) -> tuple[str, int]:
    """Evaluator-optimiser: draft, review, revise, until the review passes or rounds run out."""
    draft = model.chat([user(message)], system=DRAFT).text
    for round_no in range(1, max_rounds + 1):
        verdict = model.chat([user(draft)], system=POLICY_CHECK).text
        if verdict.startswith("PASS"):
            return draft, round_no
        draft = model.chat([user(f"Draft: {draft}\nFeedback: {verdict}")], system=REVISE).text
    return draft, max_rounds


def scripted(messages: list[Message], system: str, tools: list[dict]) -> str:
    text = messages[-1]["content"]
    if system == POLICY_CHECK:
        return "FAIL: opened items have a 15% restocking fee, so the refund is not in full." if "in full" in text else "PASS"
    if system == TONE_CHECK:
        return "PASS"
    if system == SPLIT:
        return json.dumps(["Can I return an opened speaker?", "How long does express shipping take?"])
    if system == WORKER:
        return "Express shipping takes 1-2 business days." if "express" in text else "Yes, within 30 days of delivery, less a 15% restocking fee."
    if system == COMBINE:
        return " ".join(text.split("\n"))
    if system == DRAFT:
        return "You can return the opened speaker within 30 days and we will refund you in full."
    return "You can return the opened speaker within 30 days. We will refund the price less a 15% restocking fee."


def main() -> None:
    model = get_model(ScriptedModel(scripted))
    question = "Can I return a speaker I've opened? Also how fast is express shipping?"

    draft = "You can return the opened speaker within 30 days and we will refund you in full."
    print("parallelisation:", parallel_checks(model, draft))
    print("orchestrator-workers:", orchestrator_workers(model, question))
    final, rounds = evaluator_optimiser(model, "Can I return a speaker I've opened?")
    print(f"evaluator-optimiser: passed review in round {rounds}: {final}")
    print("model calls in total:", len(model.calls))


if __name__ == "__main__":
    main()
