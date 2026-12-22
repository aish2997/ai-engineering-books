"""Exercise 4: change a workflow's steps and replay an old history against it.

    python -m ch10.solutions.ex4_nondeterminism      (needs temporalio)

`RefundAgentV2` (in ex4_changed_workflow.py) keeps the workflow name but logs to an audit activity before
the first model call. A history recorded by the original code starts with a
`call_model` activity, so replay finds a different command and fails.
"""

from __future__ import annotations

import asyncio
import tempfile
from pathlib import Path

from temporalio.testing import WorkflowEnvironment
from temporalio.worker import Replayer, Worker

from .. import temporal_agent
from ..agent import TASK
from ..shop import PersistentWorld
from ..temporal_agent import RefundAgent, Ticket, call_model, run_tool
from .ex4_changed_workflow import RefundAgentV2


async def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        temporal_agent.shop = PersistentWorld(Path(tmp) / "p.json")
        async with await WorkflowEnvironment.start_time_skipping() as env:
            async with Worker(env.client, task_queue="ex4", workflows=[RefundAgent], activities=[call_model, run_tool]):
                handle = await env.client.start_workflow(RefundAgent.run, Ticket("T-5001", TASK), id="T-5001", task_queue="ex4")
                await handle.result()
            history = await handle.fetch_history()

    await Replayer(workflows=[RefundAgent]).replay_workflow(history)
    print("original code: replay ok")
    try:
        await Replayer(workflows=[RefundAgentV2]).replay_workflow(history)
    except Exception as exc:
        print(f"changed code:  {type(exc).__name__}: {' '.join(str(exc).split())[:230]}")


if __name__ == "__main__":
    asyncio.run(main())
