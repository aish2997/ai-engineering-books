"""Exercise 1: make the agent check that a result answers the question before using it.

m02 fails because the second search returns an analyst's question that mentions
"gross margin" and the plan takes the first result containing those words. The
fix is to require the sentence that states the figure ("gross margin was").

Run from code/:  python -m ch11.solutions.ex1_check_result
"""

from common import ScriptedModel

from .. import policy
from ..agent import run_agent
from ..compare import is_right, load_multihop
from ..policy import bridge, search_policy
from ..tools import Library


def main() -> None:
    fixed = (r"gross margin in the fourth quarter.*Tessmar",
             lambda: bridge("acquisition Tessmar Pumpen", "gross margin", "Q4", must="gross margin was"))
    original = list(policy.ROUTES)
    policy.ROUTES[:] = [fixed if "Tessmar" in pattern else (pattern, make) for pattern, make in original]
    try:
        model, library = ScriptedModel(search_policy()), Library()
        runs = [(q, run_agent(model, q["question"], library)) for q in load_multihop()]
    finally:
        policy.ROUTES[:] = original
    m02 = next(run for q, run in runs if q["id"] == "m02")
    print("m02:", m02.answer)
    print(f"right: {sum(is_right(run.answer, q['expect']) for q, run in runs)}/{len(runs)}")


if __name__ == "__main__":
    main()
