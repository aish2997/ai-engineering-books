"""Exercise 1: high raw agreement, kappa below zero.

    python -m ch07.solutions.ex1_kappa_paradox
"""

from ch07.agreement import chance_agreement, cohens_kappa, print_table, raw_agreement

# 100 answers: both pass 90, each reviewer fails 5 the other passed, none failed by both.
pairs = [("pass", "pass")] * 90 + [("pass", "fail")] * 5 + [("fail", "pass")] * 5

print_table(pairs, "a", "b")
print(f"raw agreement     {raw_agreement(pairs):.3f}")
print(f"chance agreement  {chance_agreement(pairs):.3f}   (0.95 * 0.95 + 0.05 * 0.05)")
print(f"Cohen's kappa     {cohens_kappa(pairs):.2f}")
print("\nThe reviewers never agreed on a single failure. The 90% comes entirely from")
print("both passing almost everything, which chance alone predicts at 90.5%.")
