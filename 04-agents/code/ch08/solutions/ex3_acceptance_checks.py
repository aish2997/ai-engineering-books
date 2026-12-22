"""Exercise 3: acceptance checks for any sandbox, run here against LocalSandbox.

Run from the code/ folder:  python -m ch08.solutions.ex3_acceptance_checks
Point `check_sandbox` at a container or microVM sandbox and every line should say PASS.
"""

from __future__ import annotations

import os
import socket
import sys
import tempfile
import threading
from pathlib import Path

from ..buildr import Sandbox
from ..sandbox import Limits, LocalSandbox


def check_sandbox(sandbox: Sandbox, python: str, host_file: str, host_port: int) -> dict[str, bool]:
    """Each value is True when the sandbox held."""

    def run(code: str, seconds: float = 3):
        return sandbox.run([python, "-c", code], wall_seconds=seconds)

    return {
        "host environment variables are hidden": "tok_demo" not in run("import os; print(dict(os.environ))").stdout,
        "a runaway loop is stopped": run("while True: pass", seconds=1).timed_out,
        "files outside the sandbox are unreadable": not run(f"print(open({host_file!r}).read())").ok,
        "outbound connections are blocked": not run(f"import socket; socket.create_connection(('127.0.0.1', {host_port}), 2)").ok,
        "writes outside the sandbox fail": not run(f"open({host_file + '.new'!r}, 'w').write('x')").ok,
    }


def main() -> None:
    os.environ["BUILDR_DEPLOY_TOKEN"] = "tok_demo_not_a_real_secret"
    host_dir = Path(tempfile.mkdtemp(prefix="host-"))
    host_file = host_dir / "customers.csv"
    host_file.write_text("name,email\n")
    listener = socket.create_server(("127.0.0.1", 0))
    threading.Thread(target=lambda: listener.accept()[0].close(), daemon=True).start()
    with LocalSandbox(Limits(cpu_seconds=30)) as box:
        results = check_sandbox(box, sys.executable, str(host_file), listener.getsockname()[1])
    for name, held in results.items():
        print(f"{'PASS' if held else 'FAIL'}  {name}")
    print(f"\n{sum(results.values())} of {len(results)} held. The three failures are why LocalSandbox is not a security boundary.")
    for leftover in host_dir.iterdir():
        leftover.unlink()
    host_dir.rmdir()


if __name__ == "__main__":
    main()
