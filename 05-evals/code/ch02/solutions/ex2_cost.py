"""Exercise 2: a cost metric from the token counts in the traces.

The prices are invented for the exercise ($3 per million input tokens,
$15 per million output tokens). Look up your provider's current prices
before using numbers like these for a real decision.

Run from the code/ folder:  python -m ch02.solutions.ex2_cost
"""

from ch02.anatomy import load_dataset, medications_listed, run
from ch02.journa import SYSTEM_V1, SYSTEM_V2

PRICE_IN, PRICE_OUT = 3.00 / 1_000_000, 15.00 / 1_000_000  # dollars per token

dataset = load_dataset()
for name, system in [("journa-prompt-v1", SYSTEM_V1), ("journa-prompt-v2", SYSTEM_V2)]:
    result = run(name, system, dataset, medications_listed)
    steps = [r["trace"]["steps"][0] for r in result["results"]]
    tokens_in = sum(s["input_tokens"] for s in steps)
    tokens_out = sum(s["output_tokens"] for s in steps)
    cost = tokens_in * PRICE_IN + tokens_out * PRICE_OUT
    print(f"{name}: {tokens_in} in, {tokens_out} out, ${cost:.6f} total, ${cost / len(dataset):.6f} per case")
    print(f"  at 2,000 notes a day: ${cost / len(dataset) * 2000:.2f} per day")
