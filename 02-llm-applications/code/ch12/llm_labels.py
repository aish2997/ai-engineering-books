"""Train the classifier on labels written by the model.  python -m ch12.llm_labels

The situation: you have 600 unlabelled tickets and no budget for people to
label them. The model labels them once; a classifier is trained on those
labels; the classifier is then measured against human labels on the test set.
"""

from __future__ import annotations

from .data import labels, load_tickets, split, texts
from .routers import LLMRouter, train_pipeline
from .scripted_llm import make_model


def accuracy(pipeline, tickets: list[dict]) -> float:
    predicted = pipeline.predict(texts(tickets))
    return sum(p == y for p, y in zip(predicted, labels(tickets))) / len(tickets)


def main() -> None:
    train, _, test = split(load_tickets())
    llm = LLMRouter(make_model())

    llm_labelled = [{**t, "label": llm.route(t["text"]).category} for t in train]
    disagree = sum(a["label"] != b["label"] for a, b in zip(llm_labelled, train))
    print(f"model labelled {len(train)} training tickets; {disagree} differ from the human label "
          f"({disagree / len(train):.1%})")

    on_human = train_pipeline(train)
    on_llm = train_pipeline(llm_labelled)
    print(f"classifier trained on human labels: {accuracy(on_human, test):.1%} on the human-labelled test set")
    print(f"classifier trained on model labels: {accuracy(on_llm, test):.1%} on the human-labelled test set")

    print("labels needed (human labels, same test set):")
    for n in (50, 100, 200, 400, 600):
        print(f"  {n:>3} training tickets: {accuracy(train_pipeline(train[:n]), test):.1%}")


if __name__ == "__main__":
    main()
