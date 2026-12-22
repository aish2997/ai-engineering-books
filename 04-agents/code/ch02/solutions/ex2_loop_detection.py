"""Exercise 2: stop a run when the model repeats the same tool call.

Run from the code/ folder:  python -m ch02.solutions.ex2_loop_detection
"""

import json
from collections import Counter
from typing import Sequence

from agentkit import Run, Step, Tool, execute, print_run
from common import Model, ScriptedModel, assistant, call, tool_result, user
from worlds.helpline import HelplineWorld


def run_agent_no_repeats(model: Model, tools: Sequence[Tool], task: str, system: str = "", max_steps: int = 10, max_repeats: int = 3) -> Run:
    by_name = {t.name: t for t in tools}
    specs = [t.spec() for t in tools]
    run = Run(task=task, messages=[user(task)])
    seen: Counter[str] = Counter()
    while True:
        reply = model.chat(run.messages, system=system, tools=specs)
        run.model_calls += 1
        run.input_tokens += reply.input_tokens
        run.output_tokens += reply.output_tokens
        run.messages.append(assistant(reply))
        if not reply.tool_calls:
            run.final = reply.text
            return run
        repeated = False
        for tc in reply.tool_calls:
            key = tc.name + json.dumps(tc.args, sort_keys=True)
            seen[key] += 1
            if seen[key] >= max_repeats or len(run.steps) >= max_steps:
                repeated = repeated or seen[key] >= max_repeats
                # Still answer the call: tell the model why it was not run.
                run.messages.append(tool_result(tc, "error: call not run; you have made this exact call before and the result will not change", is_error=True))
                continue
            result, is_error = execute(by_name, tc)
            run.steps.append(Step(len(run.steps) + 1, tc, result, is_error))
            run.messages.append(tool_result(tc, result, is_error))
        if repeated:
            run.stop_reason = "repeated_call"
            return run
        if len(run.steps) >= max_steps:
            run.stop_reason = "max_steps"
            return run


def main() -> None:
    stuck = ScriptedModel(lambda messages, system, tools: call("lookup_order", order_id="A-1002"))
    run = run_agent_no_repeats(stuck, HelplineWorld().tools(), "Where is my order A-1002?", max_steps=20)
    print_run(run)


if __name__ == "__main__":
    main()
