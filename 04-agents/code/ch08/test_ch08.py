"""Tests for the chapter's code. Run from the code/ folder:  python -m pytest ch08 -q"""

import pytest

from agentkit import run_agent

from .buildr import SYSTEM_PROMPT, TASK, BuildrWorld, buildr_model
from .sandbox import Limits, LocalSandbox, run_once


def test_runs_code_and_captures_output():
    result = run_once("print(6 * 7)")
    assert result.ok and result.stdout.strip() == "42"


def test_timeout_kills_the_process():
    with LocalSandbox(Limits(wall_seconds=1)) as box:
        result = box.run_python("while True: pass")
        assert result.timed_out and result.exit_code is None
        assert "TIMED OUT" in result.as_text(1)


def test_environment_is_not_inherited(monkeypatch):
    monkeypatch.setenv("BUILDR_DEPLOY_TOKEN", "tok_demo_not_a_real_secret")
    result = run_once("import os; print(os.environ.get('BUILDR_DEPLOY_TOKEN'))")
    assert result.stdout.strip() == "None"


def test_file_tools_cannot_leave_the_sandbox():
    with LocalSandbox() as box:
        with pytest.raises(PermissionError):
            box.write_file("../escape.txt", "x")


def test_agent_repairs_both_bugs():
    with LocalSandbox() as box:
        run = run_agent(buildr_model(), BuildrWorld(box).tools(), TASK, system=SYSTEM_PROMPT, max_steps=20)
        results = [s.result for s in run.steps if s.call.name == "run_tests"]
        assert ["exit code 0" in r for r in results] == [False, True, False, True]
        assert "6 tag pages" in run.final
