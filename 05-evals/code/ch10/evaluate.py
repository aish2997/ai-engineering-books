"""Run every task several times and report pass rates over trials."""

from __future__ import annotations

from ch10.agent import Trajectory, run_agent
from ch10.environment import DATA, OrderDB, Toolbox
from ch10.policy import scripted_policy
from ch10.scorers import ALL
from common import get_model
from evalkit import Case, RunResult, load_cases, run_eval

TRIALS = 5
# Illustrative prices in dollars per million tokens, not any provider's price list.
PRICE_IN, PRICE_OUT = 3.00, 15.00


def cost(t: Trajectory) -> float:
    return (t.input_tokens * PRICE_IN + t.output_tokens * PRICE_OUT) / 1_000_000


def run_trial(cases: list[Case], trial: int) -> RunResult:
    by_message = {c.input["message"]: c for c in cases}

    def task(task_input: dict) -> Trajectory:
        case = by_message[task_input["message"]]
        db = OrderDB()  # every run starts from the same clean state
        model = get_model(scripted_policy(f"{case.id}/{trial}"))
        return run_agent(model, Toolbox(db, task_input.get("faults")), task_input["message"])

    return run_eval(f"trial-{trial}", task, cases, ALL)


def run_all(trials: int = TRIALS) -> list[RunResult]:
    cases = load_cases(DATA / "tasks.jsonl")
    return [run_trial(cases, n) for n in range(1, trials + 1)]


def per_task(runs: list[RunResult], scorer: str) -> dict[str, list[float]]:
    """task id -> that scorer's value on each trial."""
    values: dict[str, list[float]] = {}
    for run in runs:
        for r in run.results:
            values.setdefault(r.case.id, []).append(r.score(scorer).value)
    return values


def main() -> None:
    runs = run_all()
    n = len(runs)
    done, claimed = per_task(runs, "task_completed"), per_task(runs, "self_reported")
    partial, policy = per_task(runs, "progress"), per_task(runs, "policy_followed")
    steps = {r.case.id: [len(x.output.steps) for run in runs for x in run.results if x.case.id == r.case.id] for r in runs[0].results}

    print(f"{'task':<5}{'slice':<24}{'completed':>10}{'claimed':>9}{'progress':>10}{'policy ok':>11}{'steps':>7}")
    for r in runs[0].results:
        i = r.case.id
        print(
            f"{i:<5}{','.join(r.case.tags):<24}{int(sum(done[i])):>8}/{n}{int(sum(claimed[i])):>7}/{n}"
            f"{sum(partial[i]) / n:>10.2f}{int(sum(policy[i])):>9}/{n}{sum(steps[i]) / n:>7.1f}"
        )

    total = n * len(done)
    print(f"\n{len(done)} tasks x {n} trials = {total} runs")
    print(f"measured task completion   {sum(map(sum, done.values())) / total:.0%}")
    print(f"agent's self-reported rate {sum(map(sum, claimed.values())) / total:.0%}")
    print(f"tasks passing all {n} trials  {sum(all(v) for v in done.values())}/{len(done)}")
    print(f"tasks passing at least one {sum(any(v) for v in done.values())}/{len(done)}")
    for scorer in ("progress", "policy_followed", "no_forbidden_calls", "valid_arguments", "within_step_budget"):
        print(f"{scorer:<26} {sum(run.mean(scorer) for run in runs) / n:.2f}")

    costs = [cost(r.output) for run in runs for r in run.results]
    completed = sum(map(sum, done.values()))
    print(f"\nmean steps per run         {sum(map(sum, steps.values())) / total:.2f}")
    print(f"mean cost per run          ${sum(costs) / total:.4f}")
    print(f"cost per completed task    ${sum(costs) / completed:.4f}")


if __name__ == "__main__":
    main()
