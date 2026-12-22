"""Exercise 4: a test that fails if a framework leaks into the portable core.

Run from the code/ folder:  python -m ch09.solutions.ex4_portability_check
"""

from __future__ import annotations

import ast
from pathlib import Path

FRAMEWORKS = {"langgraph", "langchain_core", "langchain", "pydantic_ai", "google", "agent_framework"}
CH09 = Path(__file__).resolve().parent.parent
# Files that must stay framework-free: the prompt, the tools, the scenarios, the shop itself.
PORTABLE = [CH09 / "helpline_case.py", CH09.parent / "worlds" / "helpline.py"]


def imported_packages(path: Path) -> set[str]:
    """Top-level package names a file imports."""
    names: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.Import):
            names |= {alias.name.split(".")[0] for alias in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            names.add(node.module.split(".")[0])
    return names


def test_portable_core_imports_no_framework() -> None:
    for path in PORTABLE:
        leaked = imported_packages(path) & FRAMEWORKS
        assert not leaked, f"{path.name} imports {sorted(leaked)}"


if __name__ == "__main__":
    for path in sorted(CH09.glob("*.py")) + PORTABLE[1:]:
        used = sorted(imported_packages(path) & FRAMEWORKS)
        print(f"{path.name:<26} {', '.join(used) or '-'}")
    test_portable_core_imports_no_framework()
    print("ok: the portable core imports no framework")
