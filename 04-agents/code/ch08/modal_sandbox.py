"""The chapter's sandbox interface on Modal Sandboxes.

Written from Modal's documentation (checked 1 December 2026):
  https://modal.com/docs/guide/sandboxes
  https://modal.com/docs/guide/sandbox-networking
  https://modal.com/docs/guide/sandbox-files
  https://modal.com/docs/reference/modal.Sandbox
NOT EXECUTED for this book: running it needs a Modal account. `python -m
ch08.modal_sandbox` only checks, offline, that the arguments and attributes
used here exist in the installed `modal` package.

`ModalSandbox` has the same four methods as `LocalSandbox`, so
`BuildrWorld(ModalSandbox(), python="python")` runs the same agent with the
code executing in Modal's cloud instead of on your machine.
"""

from __future__ import annotations

import time
from typing import Any

from .sandbox import ExecResult

APP_NAME = "buildr-sandboxes"


def create_arguments(allow_pypi: bool = False) -> dict[str, Any]:
    """Keyword arguments for modal.Sandbox.create: image, limits and network policy."""
    import modal

    arguments: dict[str, Any] = {
        "app": modal.App.lookup(APP_NAME, create_if_missing=True),
        "image": modal.Image.debian_slim().pip_install("pytest"),  # what is installed inside
        "workdir": "/project",
        "timeout": 10 * 60,  # the sandbox is destroyed after 10 minutes whatever happens
        "idle_timeout": 120,  # or after 2 minutes with nothing running
        "cpu": 1.0,  # cores
        "memory": 1024,  # MiB
    }
    if allow_pypi:
        # An allowlist: TLS to the package index, and nothing else.
        arguments["outbound_policy"] = modal.OutboundPolicy(
            routes=[
                modal.OutboundRoute.tls(domains=["pypi.org", "files.pythonhosted.org"]),
                modal.OutboundRoute.any().block(),
            ]
        )
    else:
        arguments["block_network"] = True  # no outbound connections at all
    return arguments


class ModalSandbox:
    """A stateful session in one Modal Sandbox. Call close() when the task ends."""

    def __init__(self, allow_pypi: bool = False) -> None:
        import modal

        self.sandbox = modal.Sandbox.create(**create_arguments(allow_pypi))
        self.sandbox.filesystem.make_directory("/project")
        self._files: set[str] = set()

    def write_file(self, relative: str, text: str) -> None:
        directory = "/project/" + relative.rsplit("/", 1)[0] if "/" in relative else "/project"
        self.sandbox.filesystem.make_directory(directory)
        self.sandbox.filesystem.write_text(text, f"/project/{relative}")
        self._files.add(relative)

    def read_file(self, relative: str) -> str:
        return self.sandbox.filesystem.read_text(f"/project/{relative}")

    def list_files(self) -> list[str]:
        return sorted(self._files)  # the files this session wrote

    def run(self, argv: list[str], wall_seconds: float | None = None) -> ExecResult:
        started = time.monotonic()
        process = self.sandbox.exec(*argv, workdir="/project", timeout=int(wall_seconds or 10))
        stdout, stderr = process.stdout.read(), process.stderr.read()
        exit_code = process.wait()
        # Modal ends a command that passes its timeout; here any non-zero exit after the limit is reported as one.
        timed_out = exit_code != 0 and time.monotonic() - started >= (wall_seconds or 10)
        return ExecResult(None if timed_out else exit_code, stdout[-4000:], stderr[-4000:], timed_out, time.monotonic() - started)

    def close(self) -> None:
        self.sandbox.terminate()


def main() -> None:
    """Offline check: do the names used above exist in the installed modal package?"""
    import inspect

    import modal

    parameters = set(inspect.signature(modal.Sandbox.create).parameters)
    used = {"app", "image", "workdir", "timeout", "idle_timeout", "cpu", "memory", "block_network", "outbound_policy"}
    print(f"modal {modal.__version__}")
    print("Sandbox.create accepts:", ", ".join(sorted(used & parameters)), "| missing:", sorted(used - parameters) or "none")
    exec_parameters = set(inspect.signature(modal.Sandbox.exec).parameters)
    print("Sandbox.exec accepts:", ", ".join(sorted({"workdir", "timeout"} & exec_parameters)))
    print("Sandbox has:", ", ".join(name for name in ("filesystem", "terminate", "snapshot_filesystem") if hasattr(modal.Sandbox, name)))
    policy = modal.OutboundPolicy(routes=[modal.OutboundRoute.tls(domains=["pypi.org"]), modal.OutboundRoute.any().block()])
    print("built offline:", type(policy).__name__, "and", type(modal.Image.debian_slim().pip_install("pytest")).__name__)


if __name__ == "__main__":
    main()
