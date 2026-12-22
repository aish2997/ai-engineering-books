"""Run from the code/ folder:  python -m pytest ch05 -q"""

from common import ScriptedModel

from .analyst import SYSTEM, TASK, TodoList, grade, parse_report, verify
from .kvartal import KvartalWorld, gross_margin
from .plan_execute import run_plan_execute
from .run_no_plan import run_naive
from .run_todo import run_with_todos
from .run_verify import run_verified
from .scripted import naive_policy


def test_calculator_only_does_arithmetic():
    world = KvartalWorld()
    assert world.calculate("(431.5 - 120.4) / 431.5 * 100")["result"] == 72.0973
    by_name = {t.name: t for t in world.tools()}
    for bad in ("__import__('os')", "2 ** 8", "abs(-1)"):
        try:
            by_name["calculate"].fn(expression=bad)
        except Exception as exc:
            assert "allowed" in str(exc) or "parse" in str(exc)
        else:
            raise AssertionError(f"{bad} should be rejected")


def test_no_plan_agent_gets_two_cells_wrong_and_the_verifier_finds_both():
    world = KvartalWorld()
    run = run_naive(world)
    assert grade(run.final, world) == (10, 12)
    problems = verify(run.final, run.messages)
    assert len(problems) == 2
    assert any("HLDN 2026-Q1: no get_financials lookup" in p for p in problems)
    assert any("BRWL 2026-Q3: the report says 41.1" in p for p in problems)


def test_verifier_feedback_repairs_the_report():
    world = KvartalWorld()
    runs, problems = run_verified(ScriptedModel(naive_policy), world.tools(), TASK, SYSTEM, verify)
    assert problems == [] and len(runs) == 2
    assert grade(runs[-1].final, world) == (12, 12)


def test_todo_agent_finishes_every_item():
    world = KvartalWorld()
    run, todos = run_with_todos(world)
    assert todos.open_items() == []
    assert verify(run.final, run.messages) == []
    assert run.model_calls == 8


def test_todo_list_rejects_a_bad_item_number():
    todos = TodoList()
    todos.todo_write(["a", "b"])
    by_name = {t.name: t for t in todos.tools()}
    try:
        by_name["todo_update"].fn(item=3, status="done")
    except Exception as exc:
        assert "items 1 to 2" in str(exc)
    else:
        raise AssertionError("item 3 does not exist")


def test_plan_and_execute_replans_around_the_unfiled_quarter():
    world = KvartalWorld(unfiled={("BRWL", "2026-Q3")})
    out = run_plan_execute(world, verbose=False)
    assert len(out.plans) == 2
    report = parse_report(out.report)
    assert report["quarters"] == ["2025-Q3", "2025-Q4", "2026-Q1", "2026-Q2"]
    assert report["margins"]["BRWL"]["2025-Q3"] == gross_margin(671.2, 389.3)
    assert verify(out.report, out.log) == []
