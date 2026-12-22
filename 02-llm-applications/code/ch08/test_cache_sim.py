"""Run from the code/ folder:  python -m pytest ch08 -q"""

import pytest

from ch08.cache_sim import Block, PromptCache, auto
from ch08.pricing import OPUS, Usage, cost

DOC = Block("doc", 30_000, "5m")


def test_first_request_writes_second_reads():
    cache = PromptCache()
    assert cache.send(0, [DOC, Block("q1", 40)]).cache_write_5m == 30_000
    second = cache.send(60, [DOC, Block("q2", 40)])
    assert (second.cache_read, second.cache_write_5m, second.input) == (30_000, 0, 40)


def test_a_change_before_the_breakpoint_reads_nothing():
    cache = PromptCache()
    cache.send(0, [Block("09:00:00"), DOC])
    assert cache.send(1, [Block("09:00:01"), DOC]).cache_read == 0


def test_entry_expires_and_a_read_refreshes_it():
    cache = PromptCache()
    cache.send(0, [DOC])
    assert cache.send(299, [DOC]).cache_read == 30_000   # refreshed at 299
    assert cache.send(598, [DOC]).cache_read == 30_000   # still alive because of the refresh
    assert cache.send(900, [DOC]).cache_read == 0        # 302 seconds after the last use


def test_prefix_below_the_minimum_is_not_cached():
    cache = PromptCache(min_tokens=512)
    short = [Block("short system prompt", 300, "5m")]
    assert cache.send(0, short).cache_write_5m == 0
    assert cache.send(1, short).cache_read == 0


def test_growing_conversation_hits_through_the_lookback():
    cache = PromptCache()
    turns = [Block("system", 2_000), Block("u1", 100)]
    cache.send(0, auto(turns))
    usage = cache.send(10, auto(turns + [Block("a1", 200), Block("u2", 100)]))
    assert (usage.cache_read, usage.cache_write_5m, usage.input) == (2_100, 300, 0)


def test_more_than_four_breakpoints_is_rejected():
    with pytest.raises(ValueError):
        PromptCache().send(0, [Block(str(i), 600, "5m") for i in range(5)])


def test_cost_and_batch_discount():
    usage = Usage(input=1_000_000, output=100_000, cache_read=1_000_000)
    assert cost(usage, OPUS) == pytest.approx(4.00 + 2.00 + 0.20)
    assert cost(usage, OPUS, batch=True) == pytest.approx(3.10)
