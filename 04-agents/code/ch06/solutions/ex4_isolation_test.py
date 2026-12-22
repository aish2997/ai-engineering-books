"""Exercise 4: a test that fails if any memory operation can reach another user's rows.

Run from the code/ folder:  python -m ch06.solutions.ex4_isolation_test
(or with pytest:            python -m pytest ch06/solutions/ex4_isolation_test.py -q)
"""

from agentkit import execute
from common import call

from ..helpline_memory import memory_tools
from ..memory import MemoryStore


def test_tools_bound_to_one_user_cannot_touch_another() -> None:
    store = MemoryStore()
    fact = store.remember("omar@example.com", "fact", "Has a spare key under the mat.", "s1", "2026-11-02", key="note")
    store.remember("omar@example.com", "episode", "2026-11-02: asked about a spare key.", "s1", "2026-11-02")
    sofia = {t.name: t for t in memory_tools(store, "sofia@example.com", "s9", "2026-11-09")}

    attempts = [
        call("search_history", query="spare key"),
        call("search_history", query="spare key", user_id="omar@example.com"),
        call("delete_memory", memory_id=fact),
        call("save_memory", kind="fact", key="note", text="overwritten"),
        call("erase_my_data"),
    ]
    for attempt in attempts:
        result, _ = execute(sofia, attempt)
        assert "spare key under the mat" not in result
    # Omar's rows are exactly as they were.
    assert [m.text for m in store.profile("omar@example.com")] == ["Has a spare key under the mat."]
    assert store.count("omar@example.com", include_inactive=True) == 2


if __name__ == "__main__":
    test_tools_bound_to_one_user_cannot_touch_another()
    print("5 attempts from Sofia's session; Omar's 2 rows unchanged")
