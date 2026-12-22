"""What the agent does when the loop cuts it off."""

from common import get_model

from .agent import run_agent
from .case import QUESTION
from .policy import search_model
from .tools import Library


def main() -> None:
    library = Library()
    print(f"{'limit':28} {'searches':>8} {'calls':>6} {'tokens':>7}  answer")
    for label, limits in [("default (8 searches)", {}), ("max_searches=2", {"max_searches": 2}),
                          ("max_turns=2", {"max_turns": 2}), ("max_tokens=3000", {"max_tokens": 3000})]:
        run = run_agent(get_model(search_model()), QUESTION, library, **limits)
        print(f"{label:28} {run.searches:>8} {run.model_calls:>6} {run.tokens:>7,}  [{run.stopped}] {run.answer[:74]}")


if __name__ == "__main__":
    main()
