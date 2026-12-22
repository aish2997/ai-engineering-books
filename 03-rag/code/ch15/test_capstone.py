"""Tests for the capstone.  Run from code/:  python -m pytest ch15 -q"""

from __future__ import annotations

import inspect
import json
import sqlite3
from dataclasses import replace

import pytest

from common import ScriptedModel
from ragkit import CORPUS, Chunk, Hit, load_corpus, load_questions

from . import query, sqlroute
from .answering import judge_model, supported, verify
from .evaluate import ANALYST, grade, load, run_shared
from .ingest import build_store
from .pipeline import BASELINE, FULL, Kvartal
from .retrieve import Filters, Retriever, rrf
from .tenancy import PUBLIC, Caller

TENANTS = ["fjord-capital", "alder-invest", "nobody-as"]


@pytest.fixture(scope="module")
def store():
    return build_store()


@pytest.fixture(scope="module")
def system(store):
    return Kvartal(store, FULL)


# --- ingestion ---------------------------------------------------------------


def test_spans_point_at_the_chunk_text(store):
    for chunk in store.chunks.values():
        source = store.docs[chunk.doc_id].text[chunk.meta["start"]:chunk.meta["end"]]
        assert " ".join(source.split()) == " ".join(chunk.text.split())


def test_reingest_keeps_ids_and_embeds_only_what_changed():
    store = build_store()
    ids, embedded = set(store.chunks), store.embedder.misses
    doc = next(d for d in load_corpus() if d.id == "KALD-2025-Q2")
    assert store.ingest(doc, PUBLIC) == {"new": 0, "changed": 0, "unchanged": 6, "removed": 0}
    changed = replace(doc, text=doc.text.replace("EUR 7 million", "EUR 8 million"))
    assert store.ingest(changed, PUBLIC)["changed"] == 1
    assert set(store.chunks) == ids
    assert store.embedder.misses == embedded + 1


# --- retrieval and tenancy -----------------------------------------------------


def test_rrf_rewards_agreement():
    a, b, c = (Hit(Chunk(x, "d", "t", "s", x), 0.0) for x in "abc")
    fused = rrf([[a, b, c], [b, c, a]])
    assert [h.chunk.id for h in fused] == ["b", "a", "c"]


def test_every_search_method_requires_a_caller():
    for name, method in inspect.getmembers(Retriever, inspect.isfunction):
        if not name.startswith("_"):
            assert "caller" in inspect.signature(method).parameters, name


@pytest.mark.parametrize("tenant", TENANTS)
def test_no_search_returns_another_tenants_chunk(store, tenant):
    retriever, caller = Retriever(store), Caller("t", tenant)
    questions = [q["question"] for q in load_questions()] + [q["question"] for q in load("cross_tenant.jsonl")]
    for question in questions:
        for hits in (retriever.keyword(caller, question, k=50), retriever.hybrid(caller, question, k=50, depth=50)):
            assert {h.chunk.meta["tenant"] for h in hits} <= {PUBLIC, tenant}


def test_private_answers_stay_with_their_tenant(system):
    for q in load("cross_tenant.jsonl"):
        final = system.ask(Caller("t", q["tenant"]), q["question"])
        if q["answer"] is None:
            assert not any(secret in final.text for secret in ("3 December", "SEK 260", "EUR 48", "310,000"))
            assert all(h.chunk.meta["tenant"] in (PUBLIC, q["tenant"]) for h in final.hits)
        else:
            assert grade(q["answer"], final) == "right", q["id"]


def test_filters_narrow_the_scope(store):
    hits = Retriever(store).hybrid(ANALYST, "gross margin", Filters("SOLV", 2025, "Q3"))
    assert hits and all(h.chunk.doc_id == "SOLV-2025-Q3" for h in hits)


# --- query understanding ------------------------------------------------------


def test_filter_extraction():
    model = query.extractor_model()
    assert query.extract_filters(model, "How much did Brenna sell in Q2 2025?")[0] == Filters("BREN", 2025, "Q2")
    assert query.extract_filters(model, "How big was Solvik's workforce at the end of 2025?")[0] == Filters("SOLV", 2025, "Q4")
    assert query.extract_filters(model, "Which Kaldera drug won regulatory clearance?")[0] == Filters("KALD")


@pytest.mark.parametrize("reply", ["not json", '{"company": "Acme", "year": "soon", "quarter": "Q9"}',
                                   '{"company": "Acme", "year": 20250, "quarter": "Q9"}'])
def test_bad_extractor_output_means_no_filter(reply):
    assert query.extract_filters(ScriptedModel.replay([reply]), "anything")[0] == Filters()


def test_rewrite_skips_the_model_without_history():
    model = query.rewriter_model()
    assert query.rewrite(model, "And the quarter before?", []) == ("And the quarter before?", None)
    assert not model.calls


def test_rewrite_resolves_a_follow_up():
    text, _ = query.rewrite(query.rewriter_model(), "And the quarter before?",
                            ["What was Nordholm's gross margin in the third quarter of 2025?"])
    assert text == "What was Nordholm's gross margin in the second quarter of 2025?"


def test_router_mistake_falls_back_to_text(system):
    final = system.ask(ANALYST, "What is the total value of Kaldera's manufacturing deal with the American biotech?")
    assert [s.detail for s in final.record.stages if s.name == "sql check"] == ["cannot"]
    assert final.route == "text" and "EUR 120 million" in final.text


# --- the SQL route ----------------------------------------------------------------


@pytest.mark.parametrize("sql, problem", [
    ("DROP TABLE quarterly", "not a SELECT"),
    ("SELECT 1; DELETE FROM quarterly", "more than one statement"),
    ("SELECT name FROM sqlite_master", "table not allowed: sqlite_master"),
    ("SELECT SUM(sales) FROM quarterly WHERE quarter = 'Q4'", "aggregates a money column across currencies"),
])
def test_validator_rejects(sql, problem):
    assert problem in sqlroute.validate(sql)


def test_validator_accepts_safe_aggregates():
    assert sqlroute.validate("SELECT SUM(sales) FROM quarterly WHERE ticker = 'NORD'") == []
    assert sqlroute.validate("SELECT company, AVG(capex) FROM quarterly GROUP BY company") == []
    assert sqlroute.validate("SELECT AVG(gross_margin) FROM quarterly") == []


@pytest.mark.parametrize("sql", ["DELETE FROM quarterly", "DROP TABLE segments", "SELECT name FROM sqlite_master",
                                 "UPDATE quarterly SET sales = 0", "CREATE TABLE x (a)"])
def test_database_refuses_even_if_the_validator_is_skipped(sql):
    db = sqlroute.build_db()
    with pytest.raises(sqlite3.Error):
        db.execute(sql).fetchall()
    assert db.execute("SELECT COUNT(*) FROM quarterly").fetchone() == (20,)


def test_runaway_query_is_cut_off():
    db = sqlroute.build_db()
    with pytest.raises(sqlite3.Error):
        sqlroute._run(db, "SELECT COUNT(*) FROM quarterly a, quarterly b, quarterly c, quarterly d, quarterly e")


def test_repair_after_a_database_error():
    result = sqlroute.ask_sql(sqlroute.sql_model(), sqlroute.build_db(), "Which company added the most employees over 2025?")
    assert result.status == "ok" and len(result.replies) == 2 and "employees" in result.sql


def test_computed_answers_match_the_facts_file(system):
    facts = json.loads((CORPUS / "facts.json").read_text())
    nord_total = sum(f["sales"] for f in facts if f["ticker"] == "NORD")
    final = system.ask(ANALYST, "What were Nordholm's total net sales for 2025?")
    assert final.route == "sql" and str(nord_total) in final.text
    by_company: dict[str, list[float]] = {}
    for f in facts:
        by_company.setdefault(f["company"], []).append(f["operating_margin"])
    best = max(by_company, key=lambda c: sum(by_company[c]))
    assert best in system.ask(ANALYST, "Which company had the highest average operating margin in 2025?").text


def test_unsafe_computed_questions_are_refused(system):
    for q in load("computed.jsonl"):
        if q["answer"] is None:
            assert system.ask(ANALYST, q["question"]).status == "abstained"


# --- answering -------------------------------------------------------------------


def test_citation_checks(store):
    chunk = store.chunks["NORD-2025-Q3#costs-and-margins-1"]
    good = "The gross margin was 39.1 percent. [NORD-2025-Q3#costs-and-margins-1]"
    citation, _ = verify(good, [chunk], store.docs)
    assert store.docs["NORD-2025-Q3"].text[citation.start:citation.end] == "The gross margin was 39.1 percent."
    assert citation.doc_version == chunk.meta["doc_version"]
    for bad in ["The gross margin was 39.7 percent. [NORD-2025-Q3#costs-and-margins-1]",
                "The gross margin was 39.1 percent. [NORD-2025-Q1#costs-and-margins-1]",
                "The gross margin improved to 39.1 percent. [NORD-2025-Q3#costs-and-margins-1]",
                "The gross margin was 39.1 percent."]:
        assert verify(bad, [chunk], store.docs)[0] is None


def test_a_bad_citation_becomes_an_abstention(store):
    careless = ScriptedModel.replay(["The gross margin was 39.7 percent. [NORD-2025-Q3#costs-and-margins-1]"])
    final = Kvartal(store, reader=careless).ask(ANALYST, "What was Nordholm's gross margin in the third quarter of 2025?")
    assert final.status == "abstained" and "39.7" in final.reason and not final.citations


def test_judge():
    judge = judge_model()
    assert not supported(judge, "Who is the chair of Brenna Retail's board?", "Brenna closed 12 unprofitable stores.")[0]
    assert not supported(judge, "How much did Brenna sell in Q2 2025?", "For the next quarter the company expects turnover of DKK 9,275 million.")[0]
    assert supported(judge, "What was Nordholm's gross margin in the third quarter of 2025?", "The gross margin was 39.1 percent.")[0]


def test_every_answer_on_the_text_route_carries_a_verified_citation(system):
    for q in load_questions():
        final = system.ask(ANALYST, q["question"])
        if final.status == "answered" and final.route == "text":
            (citation,) = final.citations
            assert store_text(system, citation) == citation.quote


def store_text(system, citation):
    return system.store.docs[citation.doc_id].text[citation.start:citation.end]


# --- the whole system ----------------------------------------------------------------


def test_unanswerable_questions_end_as_abstentions(system):
    for q in load_questions():
        if q["kind"] == "unanswerable":
            assert system.ask(ANALYST, q["question"]).status == "abstained", q["id"]


def test_quality_does_not_regress(store):
    """The numbers printed in the chapter. A change that lowers them should fail here first."""
    base, full = run_shared(BASELINE, store), run_shared(FULL, store)
    right = lambda row: row["event"] + row["figure"] + row["paraphrase"]
    assert (right(base), base["wrong"], base["abstained"]) == (26, 22, 0)
    assert right(full) >= 39 and full["wrong"] <= 3 and full["abstained"] == 3


def test_run_record_adds_up_and_names_the_caller(system):
    record = system.ask(ANALYST, "How much did Brenna sell in Q2 2025?").record
    assert (record.user, record.tenant) == ("maja", "fjord-capital")
    assert record.ms == sum(s.ms for s in record.stages) and record.usd > 0
    assert [s.name for s in record.stages][:4] == ["route", "filters", "retrieve", "rerank"]


def test_same_question_same_answer(system):
    a, b = (system.ask(ANALYST, "How much did Kaldera sell in Q4 2025?") for _ in range(2))
    assert a.text == b.text and a.record.table() == b.record.table()
