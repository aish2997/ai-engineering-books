"""A local sandbox: a temporary directory, a child process, and limits.

THIS IS NOT A SECURITY BOUNDARY. Code run here is an ordinary process of
your user on your machine. It can read any file you can read, open network
connections and start other programs. What this class gives you is the
*interface* of a sandbox (files in, command, result out) and protection
against accidents: runaway loops, huge output, files written in the wrong
place by the agent's own file tools. Use it to develop and test an agent
with code you would run anyway. For code you do not trust, put the same
interface in front of a container or a microVM (see modal_sandbox.py).
"""

from __future__ import annotations

import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path

try:
    import resource  # POSIX only
except ImportError:  # Windows
    resource = None  # type: ignore[assignment]


@dataclass(frozen=True)
class Limits:
    wall_seconds: float = 10.0  # real time before the process group is killed
    cpu_seconds: int = 10  # CPU time (RLIMIT_CPU)
    memory_mb: int = 512  # address space (RLIMIT_AS); not available on macOS
    file_mb: int = 16  # largest file the process may write (RLIMIT_FSIZE)
    open_files: int = 64  # RLIMIT_NOFILE
    output_chars: int = 4000  # how much stdout/stderr is kept


@dataclass
class ExecResult:
    exit_code: int | None  # None if the process was killed for running too long
    stdout: str
    stderr: str
    timed_out: bool = False
    seconds: float = 0.0

    @property
    def ok(self) -> bool:
        return self.exit_code == 0 and not self.timed_out

    def killed_by(self) -> str | None:
        """Name of the signal that ended the process, if one did."""
        if self.exit_code is not None and self.exit_code < 0:
            return signal.Signals(-self.exit_code).name
        return None

    def as_text(self, wall_seconds: float | None = None) -> str:
        """The result as an agent should read it: what happened first, then the output."""
        if self.timed_out:
            head = f"TIMED OUT: killed after {wall_seconds:g} seconds. The code did not finish; look for a loop that never ends or a call that waits forever."
        elif self.killed_by():
            head = f"KILLED by {self.killed_by()}: a resource limit was exceeded."
        else:
            head = f"exit code {self.exit_code}"
        parts = [head]
        if self.stdout.strip():
            parts.append(f"stdout:\n{self.stdout.strip()}")
        if self.stderr.strip():
            parts.append(f"stderr:\n{self.stderr.strip()}")
        return "\n".join(parts)


def _clip(text: str, limit: int) -> str:
    """Keep the end of long output: the error is usually in the last lines."""
    if len(text) <= limit:
        return text
    return f"[{len(text) - limit:,} earlier characters dropped]\n{text[-limit:]}"


@dataclass
class LocalSandbox:
    """A working directory that lives until `close()`, and a way to run commands in it."""

    limits: Limits = field(default_factory=Limits)
    env: dict[str, str] = field(default_factory=dict)  # extra variables the code is allowed to see
    root: Path = field(init=False)

    def __post_init__(self) -> None:
        self.root = Path(tempfile.mkdtemp(prefix="sandbox-")).resolve()

    # --- files in and out ----------------------------------------------------

    def path(self, relative: str) -> Path:
        """Resolve a path and refuse anything outside the sandbox directory."""
        target = (self.root / relative).resolve()
        if not target.is_relative_to(self.root):
            raise PermissionError(f"{relative!r} is outside the sandbox")
        return target

    def write_file(self, relative: str, text: str) -> None:
        target = self.path(relative)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text)

    def read_file(self, relative: str) -> str:
        return self.path(relative).read_text()

    def list_files(self) -> list[str]:
        return sorted(str(p.relative_to(self.root)) for p in self.root.rglob("*") if p.is_file())

    # --- running code ----------------------------------------------------------

    def _environment(self) -> dict[str, str]:
        """A fresh environment: nothing is inherited from the parent except PATH."""
        return {
            "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
            "HOME": str(self.root),
            "TMPDIR": str(self.root),
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONNOUSERSITE": "1",
            **self.env,
        }

    def _apply_limits(self) -> None:
        """Runs in the child process, just before the command starts."""
        wanted = {
            "RLIMIT_CPU": self.limits.cpu_seconds,
            "RLIMIT_AS": self.limits.memory_mb * 2**20,
            "RLIMIT_FSIZE": self.limits.file_mb * 2**20,
            "RLIMIT_NOFILE": self.limits.open_files,
        }
        for name, value in wanted.items():
            try:
                resource.setrlimit(getattr(resource, name), (value, value))
            except (ValueError, OSError, AttributeError):
                pass  # this operating system does not allow the limit; see supported_limits()

    def run(self, argv: list[str], wall_seconds: float | None = None) -> ExecResult:
        """Run one command in the sandbox directory and wait for it."""
        wall = wall_seconds or self.limits.wall_seconds
        started = time.monotonic()
        process = subprocess.Popen(
            argv,
            cwd=self.root,
            env=self._environment(),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            start_new_session=True,  # its own process group, so children can be killed with it
            preexec_fn=self._apply_limits if resource else None,
        )
        timed_out = False
        try:
            stdout, stderr = process.communicate(timeout=wall)
        except subprocess.TimeoutExpired:
            timed_out = True
            os.killpg(process.pid, signal.SIGKILL)
            stdout, stderr = process.communicate()
        chars = self.limits.output_chars
        return ExecResult(None if timed_out else process.returncode, _clip(stdout, chars), _clip(stderr, chars), timed_out, time.monotonic() - started)

    def run_python(self, code: str, wall_seconds: float | None = None) -> ExecResult:
        return self.run([sys.executable, "-c", code], wall_seconds)

    def close(self) -> None:
        shutil.rmtree(self.root, ignore_errors=True)

    def __enter__(self) -> "LocalSandbox":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


def run_once(code: str, files: dict[str, str] | None = None, limits: Limits | None = None) -> ExecResult:
    """One-shot execution: a new sandbox for this code, destroyed afterwards."""
    with LocalSandbox(limits or Limits()) as sandbox:
        for name, text in (files or {}).items():
            sandbox.write_file(name, text)
        return sandbox.run_python(code)


def supported_limits() -> dict[str, bool]:
    """Which resource limits this operating system lets a process set on itself."""
    probe = (
        "import resource, json\nout = {}\n"
        "for name, value in [('RLIMIT_CPU', 5), ('RLIMIT_AS', 2**29), ('RLIMIT_FSIZE', 2**24), ('RLIMIT_NOFILE', 64)]:\n"
        "    try:\n        resource.setrlimit(getattr(resource, name), (value, value)); out[name] = True\n"
        "    except Exception:\n        out[name] = False\n"
        "print(json.dumps(out))"
    )
    import json

    done = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True)
    return json.loads(done.stdout) if done.returncode == 0 else {}
