"""Exercise 3: version 3 puts back the line the rewrite lost, then compare.

The scripted model for version 3 is version 2 with the order-status reply
restored, which is what the restored line should produce.

Run `python -m ch03.run_baseline` and `python -m ch03.run_candidate` first,
then:  python -m ch03.solutions.ex3_fix_regression
"""

from ch03.helpline import REPLIES_V1, REPLIES_V2, SYSTEM_V2
from ch03.run_baseline import CASES_PATH, RUNS_DIR
from ch03.scorers import contains_key_facts, exact_match
from common import ScriptedModel, get_model
from evalkit import RunResult, compare, load_cases, print_report, run_eval

SYSTEM_V3 = SYSTEM_V2.replace(
    "- Orders: can be cancelled",
    "- Orders: status and tracking are under Account > Orders. Orders can be cancelled",
)

ORDER_STATUS = "Where is my order? The number is A-10442."
REPLIES_V3 = {**REPLIES_V2, ORDER_STATUS: REPLIES_V1[ORDER_STATUS]}
model = get_model(ScriptedModel(lambda prompt, system: REPLIES_V3.get(prompt, "I'm not sure.")))


def helpline_v3(question: str) -> str:
    return model.complete(question, system=SYSTEM_V3).text


v2 = RunResult.load(RUNS_DIR / "helpline-v2.json")
v3 = run_eval("helpline-v3", helpline_v3, load_cases(CASES_PATH), [exact_match, contains_key_facts])
print_report(v3, by_tag=True)
diff = compare(v2, v3)["contains_key_facts"]
print(f"\ncontains_key_facts: {diff['baseline']:.2f} -> {diff['candidate']:.2f}")
print("fixed:", diff["fixed"], " regressed:", diff["regressed"])
