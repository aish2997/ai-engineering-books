"""A minimal agent: a model in a loop that picks one action at a time.

Each turn the model sees the customer's message and every step so far, and
replies with one JSON object: either a tool call or a final message. The loop
runs the tool, appends the result, and asks again until the model finishes
or the step limit is reached. Everything that happened is recorded in a
`Trajectory`.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field

from ch10.environment import REFUND_LIMIT, RETURN_WINDOW_DAYS, TOOL_SPECS, Toolbox
from common.llm import Model

SYSTEM = f"""You are Helpline, the support agent for an online electronics shop.

Policy:
- Look up an order before acting on it.
- Refunds are allowed within {RETURN_WINDOW_DAYS} days of delivery.
- Refunds over ${REFUND_LIMIT:.0f} must be escalated to a human; never issue them yourself.
- If the customer asks about one item, refund that item's price, not the order total.
- Only make changes the customer asked for.

Tools:
{chr(10).join(f"- {name}({', '.join(spec['params'])}): {spec['description']}" for name, spec in TOOL_SPECS.items())}

Reply with one JSON object and nothing else. To act:
{{"tool": "<name>", "args": {{...}}}}
To finish:
{{"final": "<message to the customer>", "resolved": true or false}}"""


@dataclass
class Step:
    tool: str
    args: dict
    result: dict


@dataclass
class Trajectory:
    message: str
    steps: list[Step] = field(default_factory=list)
    final: str = ""
    resolved: bool = False  # the agent's own claim, not a measurement
    stop_reason: str = "final"  # "final", "max_steps" or "invalid_output"
    input_tokens: int = 0
    output_tokens: int = 0
    end_state: dict = field(default_factory=dict)

    def tool_names(self) -> list[str]:
        return [s.tool for s in self.steps]


def build_prompt(message: str, steps: list[Step]) -> str:
    lines = [f"Customer: {message}", "", "Steps so far:"]
    for n, step in enumerate(steps, start=1):
        lines.append(f"{n}. {step.tool} {json.dumps(step.args)} -> {json.dumps(step.result)}")
    if not steps:
        lines.append("(none)")
    lines += ["", "Next action:"]
    return "\n".join(lines)


def run_agent(model: Model, toolbox: Toolbox, message: str, max_steps: int = 8) -> Trajectory:
    trajectory = Trajectory(message=message)
    while True:
        reply = model.complete(build_prompt(message, trajectory.steps), system=SYSTEM)
        trajectory.input_tokens += reply.input_tokens
        trajectory.output_tokens += reply.output_tokens
        try:
            action = json.loads(reply.text)
        except json.JSONDecodeError:
            trajectory.stop_reason = "invalid_output"
            break
        if "final" in action:
            trajectory.final = action["final"]
            trajectory.resolved = bool(action.get("resolved"))
            break
        if len(trajectory.steps) >= max_steps:
            trajectory.stop_reason = "max_steps"
            break
        tool, args = action.get("tool", ""), action.get("args", {})
        trajectory.steps.append(Step(tool, args, toolbox.call(tool, args)))
    trajectory.end_state = toolbox.db.snapshot()
    return trajectory
