"""A cache of model outputs, keyed by everything that determines the output.

The key is a hash of the model name, the system prompt and the user prompt.
Change any of the three and the key changes, so a stale answer can never be
served for a new prompt. Unchanged cases cost nothing to re-run.
"""

from __future__ import annotations

import hashlib
import json
import threading
from pathlib import Path

from common import Reply


def cache_key(model_name: str, system: str, prompt: str) -> str:
    payload = json.dumps([model_name, system, prompt])
    return hashlib.sha256(payload.encode()).hexdigest()


class CachedModel:
    """Wraps any model with `complete(...)`. Counts hits, misses and tokens."""

    def __init__(self, model, path: str | Path) -> None:
        self.model = model
        self.model_name = getattr(model, "name", None) or getattr(model, "model", "unknown")
        self.path = Path(path)
        self.store: dict[str, dict] = json.loads(self.path.read_text()) if self.path.exists() else {}
        self.hits = self.misses = self.tokens = 0
        self._lock = threading.Lock()  # suites run cases in parallel

    def complete(self, prompt: str, system: str = "", max_tokens: int = 16000) -> Reply:
        key = cache_key(self.model_name, system, prompt)
        with self._lock:
            cached = self.store.get(key)
        if cached is not None:
            self.hits += 1
            return Reply(**cached)
        reply = self.model.complete(prompt, system=system, max_tokens=max_tokens)
        with self._lock:
            self.misses += 1
            self.tokens += reply.input_tokens + reply.output_tokens
            self.store[key] = reply.__dict__.copy()
        return reply

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self.store))
