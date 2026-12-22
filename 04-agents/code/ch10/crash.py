"""Crash injection: kill this process at a named point.

`os._exit` ends the process at once. No `finally` block runs, no file is
flushed, no exception handler sees it: from the program's point of view it
is the same as `kill -9`, a deploy replacing the container, or the machine
losing power.
"""

from __future__ import annotations

import os

EXIT_CODE = 137  # what a shell reports for a process killed with SIGKILL


def crash_point(name: str) -> None:
    if os.environ.get("CRASH_AT") == name:
        print(f"    *** process killed at '{name}' ***", flush=True)
        os._exit(EXIT_CODE)
