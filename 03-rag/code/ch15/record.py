"""The run record: what each stage did, how long it took and what it cost.

Latency and prices here are ILLUSTRATIVE constants, chosen to have realistic
proportions (a model call is slow, a keyword search is not). They are not
measurements and not any provider's prices. Replace `LATENCY_MS` with timers
and `PRICE` with your provider's price list.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from common import Reply

# name -> (US dollars per million input tokens, per million output tokens)
PRICE = {"small": (0.50, 2.50), "large": (4.00, 20.00)}
# name -> (fixed milliseconds, milliseconds per output token)
MODEL_MS = {"small": (150.0, 8.0), "large": (400.0, 20.0)}
LATENCY_MS = {"keyword": 12.0, "vector": 25.0, "fuse": 1.0, "rerank_per_passage": 9.0, "verify": 1.0, "sql_run": 6.0}
RERANK_USD_PER_PASSAGE = 0.00002


@dataclass
class Stage:
    name: str
    ms: float
    usd: float = 0.0
    detail: str = ""


@dataclass
class RunRecord:
    user: str
    tenant: str
    question: str
    stages: list[Stage] = field(default_factory=list)

    def add(self, name: str, ms: float, usd: float = 0.0, detail: str = "") -> None:
        self.stages.append(Stage(name, ms, usd, detail))

    def add_model(self, name: str, size: str, reply: Reply, detail: str = "") -> None:
        fixed, per_token = MODEL_MS[size]
        price_in, price_out = PRICE[size]
        out = max(reply.output_tokens, 1)  # the offline token estimate rounds a one-word reply down to 0
        usd = (reply.input_tokens * price_in + out * price_out) / 1_000_000
        tokens = f"{reply.input_tokens} in, {out} out"
        self.add(name, fixed + per_token * out, usd, f"{tokens}; {detail}" if detail else tokens)

    @property
    def ms(self) -> float:
        return sum(s.ms for s in self.stages)

    @property
    def usd(self) -> float:
        return sum(s.usd for s in self.stages)

    def table(self) -> str:
        lines = [f"{'stage':<10} {'ms':>6} {'usd':>9}  detail"]
        lines += [f"{s.name:<10} {s.ms:>6.0f} {s.usd:>9.5f}  {s.detail}" for s in self.stages]
        lines.append(f"{'total':<10} {self.ms:>6.0f} {self.usd:>9.5f}")
        return "\n".join(lines)
