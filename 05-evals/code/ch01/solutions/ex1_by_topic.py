"""Exercise 1: break the v1 -> v2 change down by topic.

Run from the code/ folder:  python -m ch01.solutions.ex1_by_topic
"""

from ch01.demo_vs_eval import count_correct, load_cases
from ch01.helpline import PROMPT_V1, PROMPT_V2

cases = load_cases()
print(f"{'topic':<10}{'v1':>6}{'v2':>6}{'change':>8}")
for topic in ["orders", "shipping", "refunds", "warranty"]:
    in_topic = [c for c in cases if c["topic"] == topic]
    v1 = count_correct(in_topic, PROMPT_V1)
    v2 = count_correct(in_topic, PROMPT_V2)
    print(f"{topic:<10}{v1:>4}/{len(in_topic)}{v2:>4}/{len(in_topic)}{v2 - v1:>+8}")
