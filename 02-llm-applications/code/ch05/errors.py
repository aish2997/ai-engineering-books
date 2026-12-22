"""Two things that go wrong in a tool call, both returned to the model as results.

Run from the code/ folder:  python -m ch05.errors
"""

from __future__ import annotations

from .helpline import helpline_model
from .loop import demo
from .tools import LOOKUP_ORDER


def main() -> None:
    tools = [LOOKUP_ORDER]
    demo("an order id that does not exist", "Where is my order A-1009?", helpline_model(), tools=tools)
    print()
    demo(
        "the model sends a malformed argument",
        "Where is my order A-1001?",
        helpline_model(sloppy=True),
        tools=tools,
    )


if __name__ == "__main__":
    main()
