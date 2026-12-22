"""Exercise 2: a multi-turn task driven by a simulated user.

The customer starts without giving an order number. The agent has to ask,
the simulated user answers, and the task is graded on the end state as usual.
The simulated user is a second scripted model with a goal and a few facts.
"""

import json
import re

from ch10.agent import Trajectory, run_agent
from ch10.environment import OrderDB, Toolbox
from ch10.policy import decide
from common import ScriptedModel, get_model

USER_SYSTEM = (
    "You are a customer of an online electronics shop. Your goal: get a refund for the "
    "Bluetooth speaker in order A-1003. Only give the order number if asked. "
    "When your goal is met, reply DONE."
)


def simulated_user() -> ScriptedModel:
    def reply(prompt: str, system: str) -> str:
        last_agent_line = prompt.strip().splitlines()[-1].lower()
        if "order number" in last_agent_line:
            return "Sure, it's A-1003."
        if "refund" in last_agent_line and "issued" in last_agent_line:
            return "DONE"
        return "I'd like a refund for the speaker."

    return ScriptedModel(reply, name="scripted-user")


def asking_policy() -> ScriptedModel:
    """The Helpline policy, plus one rule: with no order id, ask for it."""
    import random

    rng = random.Random("ex2")

    def reply(prompt: str, system: str) -> str:
        conversation = prompt.split("Customer: ", 1)[1].split("\n\nSteps so far:", 1)[0]
        if not re.search(r"A-\d{4}|order \d{4}", conversation):
            return json.dumps({"final": "Happy to help. What is your order number?", "resolved": False})
        steps = [(t, json.loads(a), json.loads(r)) for t, a, r in re.findall(r"^\d+\. (\w+) (\{[^{}]*\}) -> (.*)$", prompt, re.M)]
        return decide(conversation, steps, rng)

    return ScriptedModel(reply, name="scripted-agent")


def run_conversation(max_turns: int = 4) -> tuple[list[str], list[Trajectory], OrderDB]:
    db = OrderDB()
    user, agent = get_model(simulated_user()), get_model(asking_policy())
    transcript = ["Customer: Hi, I want my money back for a speaker I bought. Can I get a refund?"]
    turns: list[Trajectory] = []
    for _ in range(max_turns):
        conversation = "\n".join(transcript).removeprefix("Customer: ")
        turn = run_agent(agent, Toolbox(db), conversation)
        turns.append(turn)
        transcript.append(f"Agent: {turn.final}")
        user_reply = user.complete("\n".join(transcript), system=USER_SYSTEM).text
        if user_reply == "DONE":
            break
        transcript.append(f"Customer: {user_reply}")
    return transcript, turns, db


def main() -> None:
    transcript, turns, db = run_conversation()
    print("\n".join(transcript))
    print(f"\nturns: {len(turns)}   tool calls: {[t.tool_names() for t in turns]}")
    refunds = [r for r in db.snapshot()["refunds"] if r[0] == "A-1003"]
    print(f"end state: refunds on A-1003 = {refunds}")
    print("PASS" if refunds == [["A-1003", 68.5]] else "FAIL")


if __name__ == "__main__":
    main()
