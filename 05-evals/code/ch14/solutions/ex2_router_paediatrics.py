"""Exercise 2: send paediatrics to the frontier model as well.

Run with `python -m ch14.solutions.ex2_router_paediatrics`.
"""

from evalkit import load_cases

from .. import router
from ..compare_models import DATA

if __name__ == "__main__":
    cases = load_cases(DATA / "test.jsonl")
    for label, departments in [("fine-tune handles paediatrics", {"general-practice", "cardiology", "paediatrics"}),
                               ("frontier handles paediatrics", {"general-practice", "cardiology"})]:
        router.TRAINED_DEPARTMENTS = departments
        run = router.run_router(cases)
        correct = router.weighted(run, lambda r: r.score("note_correct").value)
        cost = 1000 * router.weighted(run, lambda r: r.output["cost_usd"])
        print(f"{label:<32} paediatrics recall {run.mean('med_recall', 'paediatrics'):.2f}   "
              f"weighted correct {correct:.3f}   ${cost:.2f} per 1,000")
    print("Paediatrics has 30 test cases. Before acting on a 10-point gap from 30 cases, read chapter 15.")
