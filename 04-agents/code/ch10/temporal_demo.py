"""Run the Temporal refund agent against Temporal's local test server.

    python -m ch10.temporal_demo

Needs `temporalio` (see requirements.txt). The first run downloads the test
server binary. Workers run as separate processes so that one can be killed.
"""

from __future__ import annotations

import asyncio
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from temporalio.client import WorkflowHandle
from temporalio.testing import WorkflowEnvironment
from temporalio.worker import Replayer

from .agent import BIG_TASK, TASK
from .shop import PersistentWorld
from .temporal_agent import RefundAgent, Ticket
from .temporal_worker import TASK_QUEUE


def start_worker(env: WorkflowEnvironment, payments: Path, crash_at: str | None = None) -> subprocess.Popen:
    child_env = dict(os.environ)
    child_env.pop("CRASH_AT", None)
    if crash_at:
        child_env["CRASH_AT"] = crash_at
    address = env.client.service_client.config.target_host
    return subprocess.Popen([sys.executable, "-m", "ch10.temporal_worker", address, str(payments)], env=child_env)


def ledger(payments: Path) -> str:
    world = PersistentWorld(payments)
    refunds = ", ".join(f"{r['refund_id']} {r['order_id']} ${r['amount']:.2f}" for r in world.refunds) or "none"
    tickets = ", ".join(e["ticket"] for e in world.escalations) or "none"
    return f"  ledger: refunds: {refunds} | escalations: {tickets}"


async def until_waiting(handle: WorkflowHandle) -> None:
    while not await handle.query(RefundAgent.is_waiting):
        await asyncio.sleep(0.1)


async def scene_crash(env: WorkflowEnvironment, tmp: Path) -> None:
    print("1. the worker is killed after the payment call, before the result is recorded")
    payments = tmp / "one.json"
    first = start_worker(env, payments, crash_at="after_tool:issue_refund")
    handle = await env.client.start_workflow(RefundAgent.run, Ticket("T-5001", TASK), id="T-5001", task_queue=TASK_QUEUE)
    print(f"    first worker exited with code {first.wait()}")
    second = start_worker(env, payments)
    print(f"  result: {await handle.result()}")
    second.kill()
    print(ledger(payments))
    history = await handle.fetch_history()
    await Replayer(workflows=[RefundAgent]).replay_workflow(history)
    print(f"  history: {len(history.events)} events; replayed with no activity run")
    print(ledger(payments))


async def scene_approved(env: WorkflowEnvironment, tmp: Path) -> None:
    print("\n2. a $329 refund waits for approval; the worker is killed during the wait")
    payments = tmp / "two.json"
    first = start_worker(env, payments)
    handle = await env.client.start_workflow(RefundAgent.run, Ticket("T-5002", BIG_TASK), id="T-5002", task_queue=TASK_QUEUE)
    await until_waiting(handle)
    first.kill()
    print(f"    first worker killed while the workflow waits (exit code {first.wait()})")
    second = start_worker(env, payments)
    await handle.signal(RefundAgent.decide, "approve")
    print("    signal sent: approve")
    print(f"  result: {await handle.result()}")
    second.kill()
    print(ledger(payments))


async def scene_timeout(env: WorkflowEnvironment, tmp: Path) -> None:
    print("\n3. the same refund, and nobody answers for three days")
    payments = tmp / "three.json"
    worker = start_worker(env, payments)
    handle = await env.client.start_workflow(RefundAgent.run, Ticket("T-5003", BIG_TASK), id="T-5003", task_queue=TASK_QUEUE)
    print(f"  result: {await handle.result()}")
    events = (await handle.fetch_history()).events
    span = events[-1].event_time.ToDatetime() - events[0].event_time.ToDatetime()
    print(f"  first to last event in the history: {span.days} days")
    worker.kill()
    print(ledger(payments))


async def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        async with await WorkflowEnvironment.start_time_skipping() as env:
            await scene_crash(env, Path(tmp))
            await scene_approved(env, Path(tmp))
            await scene_timeout(env, Path(tmp))


if __name__ == "__main__":
    asyncio.run(main())
