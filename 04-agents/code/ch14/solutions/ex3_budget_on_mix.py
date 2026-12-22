"""Exercise 3: put a hard time budget on every ticket and see what it costs in resolutions.

Run from the code/ folder:  python -m ch14.solutions.ex3_budget_on_mix
"""

from ch14.budget import Budget, run_with_budget
from ch14.harness import FINAL, agent_policy, helpline_tools, route, system_prompt
from ch14.meter import SMALL, MeteredModel, PromptCache, Trace, metered_tools, percentile
from ch14.tickets import resolved, ticket_mix
from common import ScriptedModel, get_model
from worlds.helpline import HelplineWorld


def run_all(budget: Budget) -> None:
    cache, seconds, done, cut = PromptCache(), [], 0, 0
    for i, ticket in enumerate(ticket_mix()):
        world, trace = HelplineWorld(), Trace(ticket.id, seed=i, parallel=FINAL.parallel)
        model_name, effort = route(ticket, FINAL, trace, cache)
        weak = ticket.difficulty == "complex" and (model_name == SMALL or effort == "low")
        model = MeteredModel(get_model(ScriptedModel(agent_policy(ticket, FINAL, weak), name=model_name)), trace, model_name, effort, cache)
        run = run_with_budget(model, metered_tools(helpline_tools(world, FINAL), trace), ticket.text, system_prompt(FINAL), budget, trace)
        cut += run.stop_reason.startswith("budget")
        done += resolved(ticket, world, run.final)
        seconds.append(trace.seconds)
    print(f"  max {budget.max_seconds:>4} s: resolved {done}/40, stopped by the budget {cut}, p95 {percentile(seconds, 95):.1f} s, slowest {max(seconds):.1f} s")


def main() -> None:
    for limit in (float("inf"), 20.0, 10.0, 5.0):
        run_all(Budget(max_seconds=limit))
    print("\nA budget is checked before each model call, so a run can overshoot it by one turn.")
    print("Set it above your p99, not at your target: a budget that cuts normal runs lowers the resolution rate.")


if __name__ == "__main__":
    main()
