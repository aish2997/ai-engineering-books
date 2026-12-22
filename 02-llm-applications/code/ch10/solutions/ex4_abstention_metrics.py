"""Exercise 4: measure abstention as a classifier.

Run from code/: python -m ch10.solutions.ex4_abstention_metrics
"""

from ch10.before_after import run_all


def main() -> None:
    print(f"{'version':<24}{'abstained':>10}{'precision':>11}{'recall':>8}{'answered':>10}{'of which unsupported':>22}")
    for name, rows in run_all().items():
        abstained = [q for q, o, _ in rows if o.status == "not_found"]
        unanswerable = [q for q, _, _ in rows if not q.answerable]
        right = [q for q in abstained if not q.answerable]
        answered = [g for _, o, g in rows if o.status == "answered"]
        precision = len(right) / len(abstained) if abstained else 0.0
        recall = len(right) / len(unanswerable)
        print(f"{name:<24}{len(abstained):>10}{precision:>11.0%}{recall:>8.0%}{len(answered):>10}{answered.count('unsupported'):>22}")
    print("\nPrecision: of the times Lexa said 'not found', how often the contract really had no answer.")
    print("Recall: of the questions the contract cannot answer, how many Lexa declined.")
    print("Low recall means invented answers. Low precision means a tool people stop using.")


if __name__ == "__main__":
    main()
