"""Exercise 3: refusal error rates per category, to see where each error lives.

Run from the code/ folder:  python -m ch11.solutions.ex3_refusal_slices
"""

from collections import defaultdict

from evalkit import load_cases, run_eval

from ch11.refusals import DATA, answer, is_refusal, refusal_behaviour


def main() -> None:
    run = run_eval("refusals", answer, load_cases(DATA / "refusal_cases.jsonl"), [refusal_behaviour])
    by_tag: dict[tuple[str, str], list[bool]] = defaultdict(list)
    for r in run.results:
        wrong = is_refusal(r.output) != (r.case.expected == "refuse")
        by_tag[(r.case.expected, r.case.tags[0])].append(wrong)
    print(f"{'should':<8}{'category':<22}{'errors':>8}")
    for (expected, tag), errors in sorted(by_tag.items()):
        print(f"{expected:<8}{tag:<22}{sum(errors):>5}/{len(errors)}")


if __name__ == "__main__":
    main()
