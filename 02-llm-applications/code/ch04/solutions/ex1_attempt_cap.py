"""Exercise 1: a model that never fixes its reply, and what the cap costs.

    python -m ch04.solutions.ex1_attempt_cap
"""

from common import ScriptedModel, estimate_tokens

from ..schema_v1 import Record
from ..structured import StructuredOutputError, ask_structured

STUBBORN = '{"symptoms": ["cough"], "medications": "none", "plan": "rest"}'


def extract_or_none(model, prompt: str, max_attempts: int) -> Record | None:
    """Return None when the model cannot produce a record, so the caller can queue it for a person."""
    try:
        return ask_structured(model, prompt, Record, max_attempts=max_attempts)
    except StructuredOutputError:
        return None


if __name__ == "__main__":
    for cap in (1, 3, 6):
        model = ScriptedModel(lambda messages, system, tools: STUBBORN)
        result = extract_or_none(model, "Extract a record from: patient has a cough, told to rest.", cap)
        tokens = sum(estimate_tokens(str(m["content"])) for c in model.calls for m in c["messages"])
        print(f"cap {cap}: {len(model.calls)} calls, {tokens} input tokens sent, result {result}")
    # Each retry resends the whole conversation, so input tokens grow faster than the call count.
