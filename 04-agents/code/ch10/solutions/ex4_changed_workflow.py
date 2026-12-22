"""The changed workflow for exercise 4. It lives in its own module because
Temporal's sandbox re-imports a workflow's module by name."""

from __future__ import annotations

from datetime import timedelta

from temporalio import activity, workflow

with workflow.unsafe.imports_passed_through():
    from ch10.temporal_agent import RefundAgent, Ticket


@activity.defn
async def audit(ticket_id: str) -> None:
    pass


@workflow.defn(name="RefundAgent")
class RefundAgentV2(RefundAgent):
    """Same workflow name, one new step in front: an audit activity before the first model call."""

    @workflow.run
    async def run(self, ticket: Ticket) -> str:
        await workflow.execute_activity(audit, ticket.id, start_to_close_timeout=timedelta(seconds=5))
        return await super().run(ticket)
