"""Several tool calls in one model turn.

Run from the code/ folder:  python -m ch05.parallel
"""

from __future__ import annotations

from .helpline import helpline_model
from .loop import demo
from .tools import LOOKUP_ORDER


def main() -> None:
    demo(
        "two orders in one question",
        "Where are my orders A-1001 and A-1002?",
        helpline_model(),
        tools=[LOOKUP_ORDER],
    )


if __name__ == "__main__":
    main()
