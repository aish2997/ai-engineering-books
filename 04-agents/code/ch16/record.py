"""The run record: every model call, tool call and decision, with time and cost.

The same list of events serves three readers: the engineer debugging a run,
the dashboard that adds up latency and cost (chapter 14), and the auditor
asking who approved a refund (chapters 12 and 15).

Latency is simulated so that offline runs print the same numbers every time.
The prices and timings below are this book's illustrations, not any
provider's price list.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from common.llm import Reply, ToolCall

USD_PER_MTOK_IN = 3.00
USD_PER_MTOK_OUT = 15.00
MODEL_BASE_SECONDS = 0.50  # time before the first output token
SECONDS_PER_OUTPUT_TOKEN = 0.015
TOOL_SECONDS = {
    "find_orders": 0.12, "get_order": 0.09, "get_policy": 0.02, "refund_items": 0.48,
    "cancel_order": 0.30, "update_address": 0.30, "escalate": 0.15, "update_plan": 0.01, "remember": 0.02,
}


@dataclass
class Event:
    t: float  # seconds since the run started, on the simulated clock
    kind: str  # "model", "tool", or an audit kind such as "denied" or "approval"
    name: str = ""
    detail: str = ""
    seconds: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    cost: float = 0.0


@dataclass
class RunRecord:
    events: list[Event] = field(default_factory=list)

    @property
    def seconds(self) -> float:
        return round(sum(e.seconds for e in self.events), 2)

    @property
    def cost(self) -> float:
        return sum(e.cost for e in self.events)

    def model_call(self, reply: Reply) -> None:
        cost = (reply.input_tokens * USD_PER_MTOK_IN + reply.output_tokens * USD_PER_MTOK_OUT) / 1_000_000
        seconds = round(MODEL_BASE_SECONDS + reply.output_tokens * SECONDS_PER_OUTPUT_TOKEN, 2)
        asked = ", ".join(tc.name for tc in reply.tool_calls) or "final answer"
        self.events.append(Event(self.seconds, "model", reply.model, asked, seconds, reply.input_tokens, reply.output_tokens, cost))

    def tool_call(self, tc: ToolCall, result: str, is_error: bool) -> None:
        detail = ("ERROR " if is_error else "") + " ".join(result.split())[:70]
        self.events.append(Event(self.seconds, "tool", tc.name, detail, TOOL_SECONDS.get(tc.name, 0.10)))

    def audit(self, kind: str, detail: str) -> None:
        self.events.append(Event(self.seconds, kind, detail=detail))

    def of_kind(self, kind: str) -> list[Event]:
        return [e for e in self.events if e.kind == kind]

    def totals(self) -> dict[str, float]:
        models = self.of_kind("model")
        return {
            "model_calls": len(models),
            "tool_calls": len(self.of_kind("tool")),
            "input_tokens": sum(e.input_tokens for e in models),
            "output_tokens": sum(e.output_tokens for e in models),
            "seconds": self.seconds,
            "cost": round(self.cost, 4),
        }

    def table(self) -> str:
        lines = [f"{'t':>6}  {'kind':<9}{'what':<45}{'sec':>5}{'in':>7}{'out':>5}{'cost $':>9}"]
        for e in self.events:
            what = (f"{e.name}: {e.detail}" if e.name and e.kind == "model" else e.name or e.detail)[:44]
            numbers = f"{e.seconds:>5.2f}" if e.kind in ("model", "tool") else " " * 5
            numbers += f"{e.input_tokens:>7}{e.output_tokens:>5}{e.cost:>9.4f}" if e.kind == "model" else ""
            lines.append(f"{e.t:>6.2f}  {e.kind:<9}{what:<45}{numbers}".rstrip())
        t = self.totals()
        lines.append(
            f"total: {t['model_calls']} model calls, {t['tool_calls']} tool calls, "
            f"{t['input_tokens']} tokens in, {t['output_tokens']} out, {t['seconds']:.2f} s, ${t['cost']:.4f}"
        )
        return "\n".join(lines)
