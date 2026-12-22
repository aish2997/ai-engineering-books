"""A Temporal worker in its own process, so the demo can kill it.

    python -m ch10.temporal_worker SERVER_ADDRESS PAYMENTS_FILE
"""

from __future__ import annotations

import asyncio
import sys

from temporalio.client import Client
from temporalio.worker import Worker

from . import temporal_agent
from .shop import PersistentWorld
from .temporal_agent import RefundAgent, call_model, run_tool

TASK_QUEUE = "helpline-refunds"


async def main(address: str, payments: str) -> None:
    temporal_agent.shop = PersistentWorld(payments)
    client = await Client.connect(address)
    worker = Worker(client, task_queue=TASK_QUEUE, workflows=[RefundAgent], activities=[call_model, run_tool],
                    max_cached_workflows=0)
    print("    worker started", flush=True)
    await worker.run()


if __name__ == "__main__":
    asyncio.run(main(sys.argv[1], sys.argv[2]))
