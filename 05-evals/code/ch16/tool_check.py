"""Step 6: check the clause-lookup feature on its end state, not on its wording."""

from __future__ import annotations

from .suite import evaluate


def main() -> None:
    print("Clause lookup on the dev split: what the side panel shows afterwards")
    for version in ("v2", "v3"):
        run = evaluate(version)
        rows = [r for r in run.results if "clause_lookup" in r.case.tags]
        ok = sum(r.score("end_state").passed for r in rows)
        print(f"  {version}: end state correct {ok}/{len(rows)}")
        for r in rows:
            call = r.output["tool_calls"][0] if r.output["tool_calls"] else None
            called = f"open_clause({call['contract']}, {call['number']})" if call else "no tool call"
            state = "ok  " if r.score("end_state").passed else "FAIL"
            answer = "answer ok" if r.score("legal_correct").passed else "answer wrong"
            print(f"    {r.case.id} {state} {r.case.input['question']:<46} {called:<24} panel={r.output['opened']}  {answer}")


if __name__ == "__main__":
    main()
