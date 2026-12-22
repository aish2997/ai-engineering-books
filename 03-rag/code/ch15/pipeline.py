"""The whole system: one `ask` that runs the stages the config switches on."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

from common import Model, get_model
from ragkit import Hit, answer, reader_model

from . import query, sqlroute
from .answering import ABSTAIN, Citation, judge_model, supported, verify
from .ingest import Store, build_store
from .record import LATENCY_MS, RERANK_USD_PER_PASSAGE, RunRecord
from .rerank import rerank
from .retrieve import Filters, Retriever
from .tenancy import Caller

TOP_K = 5
DEPTH = 20  # candidates each search contributes, and the reranker reads


@dataclass(frozen=True)
class Config:
    hybrid: bool = False
    rerank: bool = False
    filters: bool = False
    verify: bool = False
    rewrite: bool = False
    sql: bool = False
    retries: int = 0  # after a failed check, answer again without the rejected source
    reader_k: int = TOP_K  # how many of the top chunks the answering model is shown


BASELINE = Config()
FULL = Config(hybrid=True, rerank=True, filters=True, verify=True, retries=1, rewrite=True, sql=True)


@dataclass
class Final:
    status: str  # "answered" or "abstained"
    text: str
    route: str = "text"
    reason: str = ""
    standalone: str = ""
    citations: list[Citation] = field(default_factory=list)
    hits: list[Hit] = field(default_factory=list)
    sql: str = ""
    record: RunRecord | None = None


class Kvartal:
    def __init__(self, store: Store | None = None, config: Config = FULL, reader: Model | None = None) -> None:
        self.store = store or build_store()
        self.config = config
        self.retriever = Retriever(self.store)
        self.db = sqlroute.build_db()
        self.reader = reader or get_model(reader_model())
        self.rewriter = get_model(query.rewriter_model())
        self.extractor = get_model(query.extractor_model())
        self.router = get_model(query.router_model())
        self.sql_writer = get_model(sqlroute.sql_model())
        self.judge = get_model(judge_model())

    def ask(self, caller: Caller, question: str, history: Sequence[str] = ()) -> Final:
        cfg = self.config
        record = RunRecord(caller.user, caller.tenant, question)

        def done(status: str, text: str, **extra) -> Final:
            return Final(status, text, standalone=question, record=record, **extra)

        if cfg.rewrite:
            question, reply = query.rewrite(self.rewriter, question, history)
            if reply:
                record.add_model("rewrite", "small", reply, question)

        if cfg.sql:
            choice, reply = query.route(self.router, question)
            record.add_model("route", "small", reply, choice)
            if choice == "sql":
                result = sqlroute.ask_sql(self.sql_writer, self.db, question)
                for reply in result.replies:
                    record.add_model("sql write", "large", reply)
                record.add("sql check", LATENCY_MS["verify"], detail=result.status + "".join(f"; {p}" for p in result.problems))
                if result.status == "ok":
                    record.add("sql run", LATENCY_MS["sql_run"], detail=f"{len(result.rows)} row(s)")
                    return done("answered", result.text, route="sql", sql=result.sql)
                if result.status != "cannot":
                    return done("abstained", ABSTAIN, route="sql", sql=result.sql, reason="; ".join(result.problems))
                # The tables cannot answer it: fall through to the documents.

        filters = Filters()
        if cfg.filters:
            filters, reply = query.extract_filters(self.extractor, question)
            record.add_model("filters", "small", reply, str(filters))

        in_scope = self.retriever.count(caller, filters)
        if cfg.hybrid:
            hits = self.retriever.hybrid(caller, question, filters, k=DEPTH if cfg.rerank else TOP_K, depth=DEPTH)
            record.add("retrieve", LATENCY_MS["keyword"] + LATENCY_MS["vector"] + LATENCY_MS["fuse"],
                       0.000001, f"hybrid, {in_scope} chunks in scope")
        else:
            hits = self.retriever.keyword(caller, question, filters, k=DEPTH if cfg.rerank else TOP_K)
            record.add("retrieve", LATENCY_MS["keyword"], detail=f"keyword, {in_scope} chunks in scope")
        if cfg.rerank:
            record.add("rerank", LATENCY_MS["rerank_per_passage"] * len(hits), RERANK_USD_PER_PASSAGE * len(hits),
                       f"{len(hits)} passages read, {min(TOP_K, len(hits))} kept")
            hits = rerank(question, hits, TOP_K)
        if not hits:
            return done("abstained", ABSTAIN, reason=f"no documents in scope for filters: {filters}")
        shown = list(hits)

        # Answer, check, and if a check fails, try again without the source that failed.
        reason = ""
        for attempt in range(1 + (cfg.retries if cfg.verify else 0)):
            if not hits:
                break
            result = answer(self.reader, question, hits[:cfg.reader_k])
            record.add_model("answer", "large", result.reply)
            if result.text.strip().startswith("I don't know"):
                reason = reason or "the model found no answer in the sources"
                break
            if not cfg.verify:
                return done("answered", result.text, hits=shown)
            citation, problem = verify(result.text, result.chunks, self.store.docs)
            record.add("verify", LATENCY_MS["verify"], detail=problem or "citation holds")
            if citation is None:
                reason = problem
                break
            ok, reply = supported(self.judge, question, citation.quote)
            record.add_model("judge", "small", reply, reply.text.strip())
            if ok:
                return done("answered", result.text, hits=shown, citations=[citation])
            reason = "the cited sentence does not answer the question"
            hits = [h for h in hits if h.chunk.id != citation.chunk_id]
        return done("abstained", ABSTAIN, hits=shown, reason=reason)
