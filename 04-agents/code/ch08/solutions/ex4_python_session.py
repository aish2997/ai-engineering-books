"""Exercise 4: a stateful Python session, where variables survive between calls.

One long-lived interpreter runs inside the sandbox directory. Each call sends
it a cell of code and reads back what the cell printed.

Run from the code/ folder:  python -m ch08.solutions.ex4_python_session
"""

from __future__ import annotations

import json
import subprocess
import sys
import threading

from ..sandbox import LocalSandbox

# The program that runs inside the sandbox: read a cell, exec it in one shared namespace, reply.
DRIVER = """
import contextlib, io, json, sys, traceback
namespace = {}
for line in sys.stdin:
    out = io.StringIO()
    try:
        with contextlib.redirect_stdout(out):
            exec(json.loads(line)["code"], namespace)
        reply = {"ok": True, "output": out.getvalue()}
    except Exception:
        reply = {"ok": False, "output": out.getvalue() + traceback.format_exc(limit=0)}
    sys.__stdout__.write(json.dumps(reply) + "\\n")
    sys.__stdout__.flush()
"""


class PythonSession:
    def __init__(self, sandbox: LocalSandbox, cell_seconds: float = 3.0) -> None:
        self.sandbox, self.cell_seconds = sandbox, cell_seconds
        self._start()

    def _start(self) -> None:
        self.process = subprocess.Popen(
            [sys.executable, "-c", DRIVER], cwd=self.sandbox.root, env=self.sandbox._environment(),
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True,
        )

    def run_cell(self, code: str) -> str:
        self.process.stdin.write(json.dumps({"code": code}) + "\n")
        self.process.stdin.flush()
        box: list[str] = []
        reader = threading.Thread(target=lambda: box.append(self.process.stdout.readline()), daemon=True)
        reader.start()
        reader.join(self.cell_seconds)
        if not box or not box[0]:
            self.process.kill()  # the only way to stop a stuck cell is to end the interpreter
            self._start()
            return f"TIMED OUT after {self.cell_seconds:g} seconds. The session was restarted: all variables are gone, files are kept."
        reply = json.loads(box[0])
        return reply["output"].strip() or ("ok" if reply["ok"] else "error")

    def close(self) -> None:
        self.process.kill()


def main() -> None:
    with LocalSandbox() as box:
        session = PythonSession(box, cell_seconds=2)
        cells = [
            "orders = [2163, 7035, 1299, 16000]",
            "print(sum(orders) // len(orders))",
            "open('orders.txt', 'w').write(str(orders))",
            "print(order_count)",
            "while True: pass",
            "print(orders)",
            "print(open('orders.txt').read())",
        ]
        for code in cells:
            print(f">>> {code}\n{session.run_cell(code)}")
        session.close()


if __name__ == "__main__":
    main()
