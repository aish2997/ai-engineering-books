"""Four ways to route a ticket, behind one interface.

Every router has `route(text) -> Routing`. The caller does not know, and does
not need to know, whether a regular expression, a trained classifier or a
model call produced the answer. That is what keeps the choice reversible.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Protocol

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline

from common import Model

from .data import labels, texts
from .scripted_llm import SYSTEM, parse_category


@dataclass
class Routing:
    category: str
    confidence: float  # 0 to 1; rules and the model report 1.0 because they have nothing better
    source: str  # "rules", "classifier" or "llm"
    input_tokens: int = 0
    output_tokens: int = 0


class Router(Protocol):
    def route(self, text: str) -> Routing: ...


# --- 1. rules ----------------------------------------------------------------

# Checked in order; the first pattern that matches wins.
RULES: list[tuple[str, str]] = [
    (r"\brefund|money back|restocking", "refund_status"),
    (r"\bcancel|change the (delivery )?address|wrong (postcode|apartment)|update the shipping address", "cancel_or_change"),
    (r"\breturn|send (it )?back|exchange", "return_request"),
    (r"warranty|faulty|defect|stopped working|won't turn on|broke|repair", "warranty_claim"),
    (r"charged|invoice|receipt|paypal|payment|discount code|\bcard\b|instalments", "payment_billing"),
    (r"where is my order|tracking|arrived|dispatched|still waiting|delivered|lost in transit|update on", "order_status"),
    (r"\bship|deliver|courier|express", "shipping_info"),
    (r"compatible|work with|battery life|waterproof|in stock|set up|bluetooth|usb|dimensions|recommend|pair", "product_question"),
]


class RulesRouter:
    def __init__(self, default: str = "order_status") -> None:
        self.rules = [(re.compile(pattern, re.IGNORECASE), category) for pattern, category in RULES]
        self.default = default

    def route(self, text: str) -> Routing:
        for pattern, category in self.rules:
            if pattern.search(text):
                return Routing(category, 1.0, "rules")
        return Routing(self.default, 0.0, "rules")


# --- 2. trained classifier ---------------------------------------------------


def train_pipeline(train: list[dict]) -> Pipeline:
    """TF-IDF features into logistic regression: the standard text-classification baseline."""
    pipeline = make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True),
        LogisticRegression(C=10, max_iter=1000),
    )
    pipeline.fit(texts(train), labels(train))
    return pipeline


class ClassifierRouter:
    def __init__(self, pipeline: Pipeline) -> None:
        self.pipeline = pipeline

    def route(self, text: str) -> Routing:
        probabilities = self.pipeline.predict_proba([text])[0]
        best = probabilities.argmax()
        return Routing(str(self.pipeline.classes_[best]), float(probabilities[best]), "classifier")


# --- 3. model call -----------------------------------------------------------


class LLMRouter:
    def __init__(self, model: Model, fallback: str = "order_status") -> None:
        self.model = model
        self.fallback = fallback

    def route(self, text: str) -> Routing:
        reply = self.model.complete(text, system=SYSTEM, max_tokens=50)
        category = parse_category(reply.text) or self.fallback
        return Routing(category, 1.0, "llm", reply.input_tokens, reply.output_tokens)


# --- 4. hybrid ---------------------------------------------------------------


class HybridRouter:
    """The classifier answers when it is confident; the model gets the rest."""

    def __init__(self, classifier: Router, llm: Router, threshold: float) -> None:
        self.classifier = classifier
        self.llm = llm
        self.threshold = threshold

    def route(self, text: str) -> Routing:
        first = self.classifier.route(text)
        if first.confidence >= self.threshold:
            return first
        return self.llm.route(text)
