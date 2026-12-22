"""Step 1 of chapter 3: an eval is a loop. No harness, no classes.

Run from the code/ folder:  python -m ch03.first_loop
"""

from ch03.helpline import helpline_v1

cases = [
    ("How long does standard shipping take?", "3 to 5 business days"),
    ("What is your return policy?", "30 days"),
    ("Do you deliver to France?", "US and Canada"),
]

passed = 0
for question, expected in cases:
    output = helpline_v1(question)
    ok = expected.lower() in output.lower()
    passed += ok
    print(f"{'PASS' if ok else 'FAIL'}  {question}")
    if not ok:
        print(f"      got: {output}")

print(f"{passed}/{len(cases)} passed")
