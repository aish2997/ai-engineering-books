"""Exercise 4: document-level permissions inside a tenant.

Run from code/:  python -m ch15.solutions.ex4_group_acl
        or:     python -m pytest ch15/solutions/ex4_group_acl.py -q

A chunk may carry `groups`: the groups allowed to read it. No `groups` means
everyone in the tenant. The caller's groups come from the session, like the
tenant. The retriever takes the visibility rule as a parameter here so that
the rule still lives in one function.
"""

from __future__ import annotations

from dataclasses import dataclass

from ragkit import Chunk

from ..ingest import build_store
from ..retrieve import Filters, Retriever
from ..tenancy import PUBLIC


@dataclass(frozen=True)
class GroupCaller:
    user: str
    tenant: str
    groups: frozenset[str] = frozenset()


def visible(caller: GroupCaller, chunk: Chunk) -> bool:
    if chunk.meta.get("tenant") == PUBLIC:
        return True
    if chunk.meta.get("tenant") != caller.tenant:
        return False
    allowed = chunk.meta.get("groups")
    return allowed is None or bool(caller.groups & set(allowed))


class AclRetriever(Retriever):
    def _scoped(self, index, caller, query, filters, k):
        hits = index.search(query, k=self.size)
        return [h for h in hits if visible(caller, h.chunk) and filters.match(h.chunk)][:k]


def _setup() -> AclRetriever:
    store = build_store()
    for chunk in store.chunks.values():
        if chunk.doc_id == "ALDER-NOTE-SOLV":  # the confidential exit plan
            chunk.meta["groups"] = ["investment-committee"]
    return AclRetriever(store)


QUESTION = "When did the investment committee decide to exit the Solvik position?"


def _docs(retriever: AclRetriever, caller: GroupCaller) -> set[str]:
    return {h.chunk.doc_id for h in retriever.hybrid(caller, QUESTION, Filters(ticker="SOLV"), k=20)}


def test_committee_member_sees_the_note():
    assert "ALDER-NOTE-SOLV" in _docs(_setup(), GroupCaller("omar", "alder-invest", frozenset({"investment-committee"})))


def test_colleague_outside_the_group_does_not():
    assert "ALDER-NOTE-SOLV" not in _docs(_setup(), GroupCaller("lina", "alder-invest", frozenset({"analysts"})))


def test_group_name_does_not_cross_tenants():
    assert "ALDER-NOTE-SOLV" not in _docs(_setup(), GroupCaller("maja", "fjord-capital", frozenset({"investment-committee"})))


def main() -> None:
    retriever = _setup()
    for caller in [GroupCaller("omar", "alder-invest", frozenset({"investment-committee"})),
                   GroupCaller("lina", "alder-invest", frozenset({"analysts"})),
                   GroupCaller("maja", "fjord-capital", frozenset({"investment-committee"}))]:
        seen = "ALDER-NOTE-SOLV" in _docs(retriever, caller)
        print(f"{caller.user:<5} {caller.tenant:<14} {sorted(caller.groups)}  sees the exit note: {seen}")


if __name__ == "__main__":
    main()
