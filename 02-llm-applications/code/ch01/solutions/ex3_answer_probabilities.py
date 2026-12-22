"""Exercise 3: the exact probability of every complete answer.

The probability of an answer is the product of the probabilities of its
tokens. Walking every path through the table gives the full distribution that
20 runs only sample from.

Run from the code/ folder:  python -m ch01.solutions.ex3_answer_probabilities
"""

from ch01.sampler import END, TABLE


def all_answers(context: str = "<start>", text: str = "", p: float = 1.0) -> list[tuple[float, str]]:
    answers: list[tuple[float, str]] = []
    for token, token_p in TABLE[context].items():
        if token == END:
            answers.append((p * token_p, text))
        else:
            answers.extend(all_answers(token, text + token, p * token_p))
    return answers


def main() -> None:
    answers = sorted(all_answers(), reverse=True)
    print(f"{len(answers)} possible answers; probabilities sum to {sum(p for p, _ in answers):.3f}")
    for p, text in answers[:6]:
        print(f"  {p:.3f}  {text}")
    right_days = sum(p for p, text in answers if "3-5" in text)
    no_wrong_fact = sum(p for p, text in answers if "3-5" in text and "$35" not in text)
    print(f"P(answer says 3-5 days)      = {right_days:.3f}")
    print(f"P(answer has no wrong fact)  = {no_wrong_fact:.3f}")
    print(f"P(all 20 runs have no wrong fact) = {no_wrong_fact ** 20:.1e}")


if __name__ == "__main__":
    main()
