"""Trajectory evaluation with agentevals, the evaluator library LangSmith uses.

Part 1 converts this chapter's `Trajectory` into the OpenAI-style message
list that agentevals expects and runs its trajectory match evaluators. That
needs no model and no key.
Part 2 sends the same task to LangSmith as an experiment with repetitions;
it runs only when LANGSMITH_API_KEY is set.

Requires: pip install agentevals langsmith   (see ch10/requirements.txt)
"""

from __future__ import annotations

import json
import os

from agentevals.trajectory.match import create_trajectory_match_evaluator

from ch10.agent import Step, Trajectory
from ch10.environment import DATA
from ch10.evaluate import run_trial
from evalkit import load_cases


def to_messages(t: Trajectory) -> list[dict]:
    """One assistant message per tool call, each followed by the tool's result."""
    messages: list[dict] = [{"role": "user", "content": t.message}]
    for step in t.steps:
        call = {"function": {"name": step.tool, "arguments": json.dumps(step.args)}}
        messages.append({"role": "assistant", "content": "", "tool_calls": [call]})
        messages.append({"role": "tool", "content": json.dumps(step.result)})
    messages.append({"role": "assistant", "content": t.final})
    return messages


def reference_messages() -> list[dict]:
    """The path we expect for task t03: look the order up, then refund it."""
    reference = Trajectory(
        message="I'd like a refund for order A-1003, the speaker doesn't suit me.",
        steps=[
            Step("lookup_order", {"order_id": "A-1003"}, {}),
            Step("issue_refund", {"order_id": "A-1003", "amount": 68.5}, {}),
        ],
        final="Your refund has been issued.",
    )
    return to_messages(reference)


def match_offline() -> None:
    cases = [c for c in load_cases(DATA / "tasks.jsonl") if c.id == "t03"]
    reference = reference_messages()
    strict = create_trajectory_match_evaluator(trajectory_match_mode="strict")
    superset = create_trajectory_match_evaluator(trajectory_match_mode="superset")
    for trial in (1, 2):
        trajectory = run_trial(cases, trial).results[0].output
        outputs = to_messages(trajectory)
        print(f"trial {trial}: {trajectory.tool_names()}")
        for name, evaluator in (("strict", strict), ("superset", superset)):
            result = evaluator(outputs=outputs, reference_outputs=reference)
            print(f"   {name:<9} key={result['key']}  score={result['score']}")


def langsmith_experiment() -> None:
    from langsmith import Client

    client = Client()
    cases = load_cases(DATA / "tasks.jsonl")
    dataset = client.create_dataset(dataset_name="helpline-agent-tasks")
    client.create_examples(
        dataset_id=dataset.id,
        examples=[{"inputs": {"task_id": c.id, **c.input}, "outputs": c.expected} for c in cases],
    )
    by_id = {c.id: c for c in cases}
    trial_counter = {"n": 0}

    def target(inputs: dict) -> dict:
        trial_counter["n"] += 1
        result = run_trial([by_id[inputs["task_id"]]], trial_counter["n"]).results[0]
        return {
            "messages": to_messages(result.output),
            "end_state": result.output.end_state,
            "completed": result.score("task_completed").passed,
        }

    def task_completed(inputs: dict, outputs: dict, reference_outputs: dict) -> bool:
        return outputs["completed"]

    client.evaluate(
        target,
        data=dataset.name,
        evaluators=[task_completed],
        experiment_prefix="helpline-scripted-agent",
        num_repetitions=5,
    )


if __name__ == "__main__":
    match_offline()
    if os.environ.get("LANGSMITH_API_KEY"):
        langsmith_experiment()
    else:
        print("\nLANGSMITH_API_KEY not set: skipping the LangSmith experiment.")
