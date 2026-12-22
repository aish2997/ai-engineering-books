"""Tests for the chapter's code. Run from the code/ folder:  python -m pytest ch07 -q"""

from common import ScriptedModel, call, tool_result, user

from .buildr import TASK, BuildrWorld, buildr_model
from .caching import PromptCache
from .context import STRUCTURED_INSTRUCTIONS, Compactor, clear_old_results, scripted_summariser
from .loop import count_tokens, run_with_context


def _history(n: int) -> list[dict]:
    model = ScriptedModel.replay([call("read_file", path=f"f{i}.py") for i in range(n)])
    messages = [user("task: never use float arithmetic on money.")]
    for i in range(n):
        reply = model.chat(messages)
        messages += [{"role": "assistant", "content": "", "tool_calls": reply.tool_calls}, tool_result(reply.tool_calls[0], "x" * 2000)]
    return messages


def test_clearing_keeps_recent_results_and_every_call():
    messages = _history(8)
    cleared = clear_old_results(messages, keep=3)
    results = [m for m in cleared if m["role"] == "tool"]
    assert [len(m["content"]) == 2000 for m in results] == [False] * 5 + [True] * 3
    assert len(cleared) == len(messages) and messages[2]["content"] == "x" * 2000  # original untouched


def test_compaction_never_orphans_a_tool_result():
    messages = _history(8)
    compactor = Compactor(scripted_summariser(), STRUCTURED_INSTRUCTIONS, trigger_tokens=1000, keep_recent=5)
    compacted = compactor(messages)
    assert compacted[0]["role"] == "user" and compacted[1]["role"] == "assistant"
    assert "never use float arithmetic on money" in compacted[0]["content"]
    assert count_tokens(compacted) < count_tokens(messages)


def test_cache_reads_the_previous_request_as_a_prefix():
    cache = PromptCache(min_tokens=1)
    blocks = ["tools" * 50, "system" * 50, "m1" * 50]
    assert cache.request(blocks).read == 0
    usage = cache.request([*blocks, "m2" * 50, "m3" * 50], now=1)
    assert usage.write == 50 and usage.uncached == 0 and usage.read == usage.total - 50


def test_cache_entry_expires_and_changed_prefix_misses():
    cache = PromptCache(min_tokens=1, ttl_seconds=300)
    blocks = ["tools" * 50, "system" * 50, "m1" * 50]
    cache.request(blocks, now=0)
    assert cache.request(blocks, now=301).read == 0
    assert cache.request(["TOOLS" * 50, *blocks[1:]], now=302).read == 0


def test_lean_run_keeps_the_rule_and_passes_tests():
    with BuildrWorld(lean=True) as world:
        out = run_with_context(buildr_model(), world.tools(), TASK, system=world.system_prompt())
        assert not world.uses_float_for_money()
        assert out.run.steps[-1].result.startswith("58 passed, 0 failed")
