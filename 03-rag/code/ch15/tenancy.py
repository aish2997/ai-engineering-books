"""Who is asking, and what they may see.

A `Caller` is built by the server from the authenticated session. Nothing in
this package builds one from the question text or from a model's output.
"""

from __future__ import annotations

from dataclasses import dataclass

from ragkit import Chunk

PUBLIC = "public"  # the published reports, visible to every tenant


@dataclass(frozen=True)
class Caller:
    user: str
    tenant: str


def visible(caller: Caller, chunk: Chunk) -> bool:
    """The one rule: public documents, plus the caller's own tenant's."""
    return chunk.meta.get("tenant") in (PUBLIC, caller.tenant)
