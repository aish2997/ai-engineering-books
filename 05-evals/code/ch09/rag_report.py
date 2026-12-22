"""End-to-end RAG eval that says which stage each failure belongs to."""

from __future__ import annotations

from collections import Counter

from ch09.corpus import answer_chunks, load_chunks, load_questions
from ch09.judges import answer_relevant, citation_accuracy, get_judge, groundedness, is_refusal
from ch09.pipeline import RagOutput, RagPipeline
from ch09.retrievers import ImprovedRetriever, KeywordRetriever
from evalkit import Case, CaseResult, RunResult, Score, run_eval

CHUNKS = {c.id: c for c in load_chunks()}
JUDGE = get_judge()


def answerable(case: Case) -> bool:
    return bool(answer_chunks(case))


def correct(case: Case, out: RagOutput) -> Score:
    """Answerable: every expected fact appears. Unanswerable: the system refused."""
    if not answerable(case):
        ok = is_refusal(out.answer)
        return Score("correct", float(ok), "" if ok else "answered a question with no answer in the corpus")
    if is_refusal(out.answer):
        return Score("correct", 0.0, "refused")
    missing = [f for f in case.expected["facts"] if not any(alt in out.answer for alt in f.split("|"))]
    return Score("correct", float(not missing), f"missing {missing}" if missing else "")


def retrieval_hit(case: Case, out: RagOutput) -> Score:
    missing = sorted(answer_chunks(case) - set(out.retrieved))
    return Score("retrieval_hit", float(not missing), f"missing {missing}" if missing else "")


def grounded(case: Case, out: RagOutput) -> Score:
    value, unsupported = groundedness(JUDGE, out.answer, [CHUNKS[i] for i in out.retrieved])
    return Score("grounded", value, "; ".join(unsupported))


def citations(case: Case, out: RagOutput) -> Score:
    value, problems = citation_accuracy(JUDGE, out.answer, out.retrieved, CHUNKS)
    return Score("citations", value, "; ".join(problems))


def relevant(case: Case, out: RagOutput) -> Score:
    ok = answer_relevant(JUDGE, case.input, out.answer)
    return Score("relevant", float(ok), "" if ok else "does not address the question")


SCORERS = [correct, retrieval_hit, grounded, citations, relevant]


def attribute(result: CaseResult) -> str:
    """Name the stage responsible for a wrong answer."""
    passed = {s.name: s.passed for s in result.scores}
    if passed["correct"]:
        return "ok"
    if not answerable(result.case):
        return "generation: should have refused"
    if not passed["retrieval_hit"]:
        if is_refusal(result.output.answer):
            return "retrieval: miss, model refused"
        return "retrieval: miss, model answered anyway"
    if not passed["grounded"]:
        return "generation: unsupported claim"
    return "generation: grounded but wrong"


def run(retriever) -> RunResult:
    cases = load_questions()
    questions = {c.id: c.input for c in cases}
    pipeline = RagPipeline(retriever, list(CHUNKS.values()), questions)
    return run_eval(retriever.name, pipeline.answer, cases, SCORERS)


def report(run_result: RunResult) -> None:
    n = len(run_result.results)
    print(f"=== {run_result.name}: {n} questions ===")
    print(f"end-to-end correct   {run_result.mean('correct'):.0%}")
    answerable_results = [r for r in run_result.results if answerable(r.case)]
    hits = sum(r.score("retrieval_hit").passed for r in answerable_results)
    print(f"retrieval hit@5      {hits}/{len(answerable_results)} answerable questions")
    print(f"fully grounded       {n - len(run_result.failures('grounded'))}/{n}")
    print(f"citations all valid  {n - len(run_result.failures('citations'))}/{n}")
    print(f"on topic             {n - len(run_result.failures('relevant'))}/{n}")

    causes = Counter(attribute(r) for r in run_result.results)
    print("\nAttribution of wrong answers:")
    for cause, count in sorted(causes.items()):
        if cause != "ok":
            ids = [r.case.id for r in run_result.results if attribute(r) == cause]
            print(f"  {count:>2}  {cause:<40} {' '.join(ids)}")

    flagged = [
        r for r in run_result.results
        if attribute(r) == "ok" and not (r.score("grounded").passed and r.score("citations").passed)
    ]
    print("\nCorrect answers with a defect:")
    for r in flagged:
        reason = r.score("grounded").reason or r.score("citations").reason
        print(f"  {r.case.id}  {reason}")
    print()


def main() -> None:
    chunks = list(CHUNKS.values())
    for retriever in (KeywordRetriever(chunks), ImprovedRetriever(chunks)):
        report(run(retriever))


if __name__ == "__main__":
    main()
