"""What the verdict parser does with the replies judges really send.

    python -m ch06.parse_demo
"""

from .judge import parse_verdict

REPLIES = [
    '{"reasoning": "Matches the policy.", "verdict": "PASS"}',
    '```json\n{"verdict": "FAIL", "reason": "States 14 days; policy says 30."}\n```',
    'Here is my assessment:\n{"reasoning": "No claim is wrong.", "verdict": "pass"}\nLet me know if you need more.',
    "4/5. The answer is clear and addresses the question.",
    "Verdict: FAIL. The answer invents a fee.",
    "It could PASS on tone but should FAIL on accuracy.",
    '{"reasoning": "Looks fine", "verdict": "MOSTLY"}',
    "",
]

if __name__ == "__main__":
    for text in REPLIES:
        v = parse_verdict(text)
        label = {True: "PASS", False: "FAIL", None: "unparsed"}[v.passed]
        print(f"{label:<9} <- {text[:70]!r}")
