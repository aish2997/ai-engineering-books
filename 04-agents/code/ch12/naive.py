"""The rule lives only in the prompt, and the model breaks it.

Run from the code/ folder:  python -m ch12.naive
"""

from agentkit import print_run, run_agent
from worlds.helpline import SYSTEM_PROMPT, HelplineWorld

from .agent import TASKS, helpline_model


def main() -> None:
    world = HelplineWorld()
    rule = next(line for line in SYSTEM_PROMPT.splitlines() if "$200" in line)
    print(f"system prompt says: {rule.strip()}\n")
    run = run_agent(helpline_model(), world.tools(), TASKS["monitor"], system=SYSTEM_PROMPT)
    print_run(run, width=110)
    print(f"\nrefunds actually paid: {world.refunds}")
    print(f"escalations: {world.escalations}")


if __name__ == "__main__":
    main()
