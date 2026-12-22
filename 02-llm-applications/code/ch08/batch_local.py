"""The shape of a batch job, run locally against the scripted model.

A real batch API takes the requests, returns an id at once, and has the
results ready later, in any order, some of them failed. This file imitates
that so the surrounding code (ids, joining, retrying) can be tested offline.

Run from the code/ folder:  python -m ch08.batch_local
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from common import Message, Model, Reply, ScriptedModel, get_model

from ch08.pricing import OPUS, Usage, cost

FILINGS = {f"filing-{i:03d}": f"Company {i} 10-Q: revenue ${300 + 7 * i}.{i % 10} million, up {3 + i % 9}% year over year."
           for i in range(1, 9)}
SYSTEM = "Summarise the filing in one sentence for an analyst."


def scripted() -> Model:
    def policy(messages: Sequence[Message], system: str, tools: Sequence[dict]) -> Reply:
        text = messages[-1]["content"]
        # Token counts as they would be for a real 30,000-token filing and a 700-token summary.
        return Reply(text="Summary: " + text.split(": ", 1)[1], input_tokens=30_600, output_tokens=700)

    return get_model(ScriptedModel(policy, name="kvartal-scripted"))


@dataclass
class BatchResult:
    custom_id: str
    type: str  # "succeeded" or "errored"
    reply: Reply | None = None


class LocalBatch:
    """Imitates a batch endpoint: results come back reversed, and any request
    whose id is in `fail_once` errors the first time it is submitted."""

    def __init__(self, model: Model, fail_once: set[str]) -> None:
        self.model, self.fail_once = model, set(fail_once)

    def run(self, requests: Sequence[dict]) -> list[BatchResult]:
        results = []
        for request in requests:
            if request["custom_id"] in self.fail_once:
                self.fail_once.discard(request["custom_id"])
                results.append(BatchResult(request["custom_id"], "errored"))
            else:
                reply = self.model.chat(request["messages"], system=request["system"])
                results.append(BatchResult(request["custom_id"], "succeeded", reply))
        return results[::-1]


def main() -> None:
    batch = LocalBatch(scripted(), fail_once={"filing-005"})
    requests = [{"custom_id": name, "system": SYSTEM, "messages": [{"role": "user", "content": text}]}
                for name, text in FILINGS.items()]

    summaries: dict[str, str] = {}
    usage = Usage()
    for attempt in (1, 2):
        results = batch.run(requests)
        failed = {r.custom_id for r in results if r.type != "succeeded"}
        for r in results:
            if r.reply:
                summaries[r.custom_id] = r.reply.text  # joined by id, never by position
                usage += Usage(input=r.reply.input_tokens, output=r.reply.output_tokens)
        print(f"attempt {attempt}: submitted {len(requests)}, first result back is {results[0].custom_id}, "
              f"succeeded {len(results) - len(failed)}, failed {sorted(failed)}")
        requests = [r for r in requests if r["custom_id"] in failed]
        if not requests:
            break

    for name in list(FILINGS)[:3]:
        print(f"  {name}: {summaries[name]}")
    print(f"{len(summaries)} of {len(FILINGS)} summaries stored")
    print(f"cost at standard prices ${cost(usage, OPUS):.4f}, at batch prices ${cost(usage, OPUS, batch=True):.4f}")


if __name__ == "__main__":
    main()
