"""One question, three contexts.

Run from the code/ folder:  python -m ch06.lost
"""

from __future__ import annotations

from .context import documents_first, question_first, select_clauses, selected
from .contract import load_clauses, load_questions, load_text
from .reader import grade, reader_model


def main() -> None:
    contract, clauses = load_text(), load_clauses()
    item = load_questions()[0]
    question = item["question"]
    model = reader_model()
    print(f"Q: {question}\n")

    contexts = {
        "whole contract, question first": question_first(contract, question),
        "whole contract, question last": documents_first(contract, question),
        "3 selected clauses, labelled, quote first": selected(clauses, question),
    }
    for name, (system, prompt) in contexts.items():
        reply = model.complete(prompt, system=system)
        print(f"--- {name}  ({reply.input_tokens:,} input tokens) -> {grade(item, reply)}")
        print(reply.text, "\n")

    print("clauses selected:", [f"{c.number} {c.title}" for c in select_clauses(clauses, question)])


if __name__ == "__main__":
    main()
