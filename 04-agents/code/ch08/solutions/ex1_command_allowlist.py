"""Exercise 1: only let the agent run the commands the task needs.

Run from the code/ folder:  python -m ch08.solutions.ex1_command_allowlist
"""

from __future__ import annotations

import sys

from ..sandbox import ExecResult, LocalSandbox

ALLOWED_PREFIXES = [
    [sys.executable, "-m", "pytest"],
    [sys.executable, "-c"],
]


class AllowlistedSandbox(LocalSandbox):
    """A LocalSandbox that refuses any command not on the list. The refusal is a result the agent can read."""

    def run(self, argv: list[str], wall_seconds: float | None = None) -> ExecResult:
        if not any(argv[: len(prefix)] == prefix for prefix in ALLOWED_PREFIXES):
            shown = " ".join(argv).replace(sys.executable, "python")[:60]
            return ExecResult(126, "", f"refused: `{shown}` is not an allowed command. Allowed: python -m pytest ..., python -c <code>.")
        return super().run(argv, wall_seconds)


def main() -> None:
    with AllowlistedSandbox() as box:
        for argv in ([sys.executable, "-c", "print('hello')"], ["curl", "https://example.com/install.sh"], [sys.executable, "-m", "pip", "install", "requests"], ["rm", "-rf", "/"]):
            result = box.run(argv)
            shown = " ".join(argv).replace(sys.executable, "python")
            print(f"{shown:<40} -> {(result.stdout or result.stderr).strip()[:70]}")
    print("\nLimit of this control: `python -c` can still do anything Python can. An allowlist narrows the")
    print("accidents and the obvious abuse; it does not replace isolation.")


if __name__ == "__main__":
    main()
