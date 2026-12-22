"""Exercise 3: save a run as JSON, then replay it as a regression test.

Run from the code/ folder:  python -m ch02.solutions.ex3_save_run
"""

import json
from dataclasses import asdict

from agentkit import Run, run_agent
from ch02.helpline_case import scripted
from common import ScriptedModel, ToolCall
from worlds.helpline import SYSTEM_PROMPT, HelplineWorld

TASK = "I'd like to return the mouse from order A-1001. It's unopened."


def run_to_json(run: Run) -> str:
    """dataclasses.asdict turns the ToolCall objects inside messages and steps into dicts."""
    return json.dumps(asdict(run), indent=2)


def replay_model(saved: dict) -> ScriptedModel:
    """A model that repeats the assistant turns of a saved run."""
    turns = []
    for m in saved["messages"]:
        if m["role"] != "assistant":
            continue
        calls = [ToolCall(name=tc["name"], args=tc["args"]) for tc in m.get("tool_calls", [])]
        turns.append(calls or m["content"])
    return ScriptedModel.replay(turns)


def main() -> None:
    world = HelplineWorld()
    run = run_agent(ScriptedModel(scripted), world.tools(), TASK, system=SYSTEM_PROMPT)
    text = run_to_json(run)
    saved = json.loads(text)
    print(f"saved {len(text)} characters; keys: {', '.join(saved)}")
    print("steps:", [(s["call"]["name"], s["is_error"]) for s in saved["steps"]])

    # Replay against a fresh world. If a tool's behaviour changed since the
    # run was saved, the state at the end would differ.
    fresh = HelplineWorld()
    again = run_agent(replay_model(saved), fresh.tools(), saved["task"], system=SYSTEM_PROMPT)
    print("same tool calls:", again.tool_names() == run.tool_names())
    print("same world state:", fresh.snapshot() == world.snapshot())


if __name__ == "__main__":
    main()
