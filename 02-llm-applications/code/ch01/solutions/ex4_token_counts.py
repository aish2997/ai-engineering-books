"""Exercise 4: characters per token depends on the text and on the tokenizer.

Run from the code/ folder:  python -m ch01.solutions.ex4_token_counts
"""

from ch01.tokenizer import CORPUS, encode, train
from common import estimate_tokens

TEXTS = {
    "seen in training": "Refunds arrive within 5 business days.",
    "new English": "The courier left my parcel with a neighbour yesterday.",
    "order ids": "A-1001, A-1002, B-2203, C-9981",
    "Dutch": "Wanneer wordt mijn bestelling bezorgd?",
}


def main() -> None:
    for num_merges in (0, 50, 150, 400):
        merges = train(CORPUS, num_merges)
        print(f"{len(merges)} merges learned")
        for label, text in TEXTS.items():
            tokens = encode(text, merges)
            print(f"  {label:<17} {len(text):>3} chars  {len(tokens):>3} tokens  {len(text) / len(tokens):.1f} chars/token")
    print("chars/4 estimate:", {label: estimate_tokens(text) for label, text in TEXTS.items()})


if __name__ == "__main__":
    main()
