"""Token counting and document blocks with the Anthropic Python SDK.

Written from the documentation (checked 1 December 2026):
  https://platform.claude.com/docs/en/build-with-claude/token-counting
  https://platform.claude.com/docs/en/build-with-claude/pdf-support
  https://platform.claude.com/docs/en/build-with-claude/citations  (plain-text document blocks)
NOT executed for the book: it needs `pip install anthropic` and credentials.
"""

from __future__ import annotations

import base64

import anthropic

from .context import QUOTE_FIRST, SYSTEM, render, select_clauses
from .contract import TITLE, load_clauses, load_text

MODEL = "claude-opus-5-5"
client = anthropic.Anthropic()  # reads the API key from the environment


def count(messages: list[dict], system: str = SYSTEM) -> int:
    """Exact input-token count for a request, without running the model."""
    return client.messages.count_tokens(model=MODEL, system=system, messages=messages).input_tokens


def text_document(text: str, title: str) -> dict:
    """A plain-text document block: the API labels the document for you."""
    return {
        "type": "document",
        "source": {"type": "text", "media_type": "text/plain", "data": text},
        "title": title,
    }


def pdf_document(path: str) -> dict:
    """A PDF document block. Each page reaches the model as extracted text plus an image."""
    with open(path, "rb") as f:
        data = base64.standard_b64encode(f.read()).decode("utf-8")
    return {"type": "document", "source": {"type": "base64", "media_type": "application/pdf", "data": data}}


def main() -> None:
    question = "How much notice must Brightwater give to terminate the agreement for convenience?"
    ask = {"type": "text", "text": f"{QUOTE_FIRST}\n\nQuestion: {question}"}

    # 1. Count before sending: the whole contract against three selected clauses.
    whole = [{"role": "user", "content": [text_document(load_text(), TITLE), ask]}]
    chosen = select_clauses(load_clauses(), question, k=3)
    small = [{"role": "user", "content": [text_document(render(chosen), TITLE), ask]}]
    print("whole contract:", count(whole), "input tokens")
    print("3 clauses:     ", count(small), "input tokens")

    # 2. Send the smaller request. The document block comes before the question.
    response = client.messages.create(model=MODEL, max_tokens=2000, system=SYSTEM, messages=small)
    for block in response.content:
        if block.type == "text":
            print(block.text)
    print("billed input tokens:", response.usage.input_tokens)

    # 3. The same question against a PDF of the signed contract, if you have one:
    # scanned = [{"role": "user", "content": [pdf_document("contract.pdf"), ask]}]
    # print("PDF:", count(scanned), "input tokens")


if __name__ == "__main__":
    main()
