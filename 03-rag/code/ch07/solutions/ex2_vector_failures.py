"""Exercise 2: classify the failures of the vector-search pipeline.

Run from code/:  python -m ch07.solutions.ex2_vector_failures
"""

from ..failures import show
from ..pipeline import build
from ..run_all import run


def main() -> None:
    for retriever in ("keyword", "vector"):
        pipeline = build(retriever, k=5)
        print(f"--- {retriever} ---")
        show(run(pipeline), pipeline.k, detail=False)
        print()


if __name__ == "__main__":
    main()
