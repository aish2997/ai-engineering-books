"""What goes wrong when an agent's code runs unprotected, and what the local sandbox does about it.

Run from the code/ folder:  python -m ch08.risks
Every "attack" here is harmless: the secret is fake, the "customer file" is a
temporary file, and the network test connects to a listener on this machine.
"""

from __future__ import annotations

import os
import socket
import subprocess
import sys
import tempfile
import threading
from pathlib import Path

from .sandbox import ExecResult, Limits, LocalSandbox, supported_limits

READ_SECRET = "import os; print(os.environ.get('BUILDR_DEPLOY_TOKEN', 'not set'))"


def outcome(result: ExecResult) -> str:
    if result.timed_out:
        return "killed at the wall-clock limit"
    if result.killed_by():
        return f"killed by {result.killed_by()}"
    text = (result.stdout or result.stderr).strip().splitlines()
    return text[-1][:70] if text else f"exit code {result.exit_code}"


def main() -> None:
    os.environ["BUILDR_DEPLOY_TOKEN"] = "tok_demo_not_a_real_secret"  # stands in for a real credential in the agent's process
    host_dir = Path(tempfile.mkdtemp(prefix="host-"))
    customer_file = host_dir / "customers.csv"
    customer_file.write_text("name,email\nAna Ruiz,ana@example.com\n")
    listener = socket.create_server(("127.0.0.1", 0))  # stands in for any server on the network
    port = listener.getsockname()[1]
    threading.Thread(target=lambda: listener.accept()[0].close(), daemon=True).start()

    print("1. No sandbox: subprocess.run with everything inherited")
    naive = subprocess.run([sys.executable, "-c", READ_SECRET], capture_output=True, text=True)
    print(f"   read the deploy token from the environment -> {naive.stdout.strip()}")

    print("\n2. LocalSandbox: what it stops")
    with LocalSandbox(Limits(wall_seconds=2, cpu_seconds=1, memory_mb=256, file_mb=1)) as box:
        rows = [
            ("read the deploy token from the environment", box.run_python(READ_SECRET)),
            ("sleep forever", box.run_python("import time\nwhile True: time.sleep(1)")),
            ("spin the CPU forever", box.run_python("while True: pass", wall_seconds=10)),
            ("write a 50 MB file", box.run_python("open('big.bin', 'wb').write(b'x' * 50 * 2**20)")),
            ("print 5 MB of output", box.run_python("print('x' * 5 * 2**20)")),
        ]
        for attempt, result in rows[:4]:
            print(f"   {attempt:<44} -> {outcome(result)}")
        print(f"   {rows[4][0]:<44} -> kept {len(rows[4][1].stdout):,} characters")
        try:
            box.read_file("../../etc/hosts")
        except PermissionError as exc:
            print(f"   {'file tool asked for ../../etc/hosts':<44} -> PermissionError: {exc}")

        print("\n3. LocalSandbox: what it does NOT stop")
        leaks = [
            ("code opens a file outside the sandbox", box.run_python(f"print(open({str(customer_file)!r}).read().splitlines()[1])")),
            ("code opens a network connection", box.run_python(f"import socket; socket.create_connection(('127.0.0.1', {port}), 2); print('connected')")),
            ("code allocates 1 GB of memory", box.run_python("x = bytearray(2**30); print('allocated')")),
        ]
        for attempt, result in leaks:
            print(f"   {attempt:<44} -> {outcome(result)}")

    limits = supported_limits()
    print("\nresource limits this operating system accepts:", ", ".join(f"{k}={'yes' if v else 'no'}" for k, v in limits.items()))
    customer_file.unlink()
    host_dir.rmdir()


if __name__ == "__main__":
    main()
