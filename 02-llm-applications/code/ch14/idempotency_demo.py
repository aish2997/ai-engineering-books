"""A retry after a timeout repeats a side effect unless the call carries an idempotency key.

Run from code/:  python -m ch14.idempotency_demo
"""
from __future__ import annotations

from ch14.errors import ModelTimeout


class PaymentService:
    """Stands in for any system a tool call changes. The first response is lost on the way back."""

    def __init__(self) -> None:
        self.refunds: list[tuple[str, float]] = []
        self.seen: dict[str, str] = {}
        self.lose_next_response = True

    def refund(self, order_id: str, amount: float, idempotency_key: str | None = None) -> str:
        if idempotency_key and idempotency_key in self.seen:
            return self.seen[idempotency_key]  # same request as before: return the first result
        self.refunds.append((order_id, amount))
        receipt = f"refund-{len(self.refunds)}"
        if idempotency_key:
            self.seen[idempotency_key] = receipt
        if self.lose_next_response:
            self.lose_next_response = False
            raise ModelTimeout("the refund went through, but the response never arrived")
        return receipt


def refund_with_retry(service: PaymentService, key: str | None) -> str:
    for _ in range(2):
        try:
            return service.refund("A-1001", 39.99, idempotency_key=key)
        except ModelTimeout:
            continue
    raise RuntimeError("gave up")


if __name__ == "__main__":
    for label, key in [("without a key", None), ("with a key", "refund:A-1001:conversation-812")]:
        service = PaymentService()
        receipt = refund_with_retry(service, key)
        total = sum(amount for _, amount in service.refunds)
        print(f"{label}: receipt {receipt}, refunds issued {len(service.refunds)}, customer received ${total:.2f}")
