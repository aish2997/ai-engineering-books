"""Run from the code/ folder:  python -m pytest ch06 -q"""

from common import ScriptedModel, call, user
from worlds.helpline import HelplineWorld

from .checkpoint import Checkpointer, from_json, to_json
from .helpline_memory import end_session, memory_tools, turn
from .memory import MemoryStore, NotesFile
from .run_memory import OMAR, S1, S2, session
from .scripted import extractor_policy, support_policy


def _models():
    return ScriptedModel(support_policy), ScriptedModel(extractor_policy)


def test_notes_file_round_trip(tmp_path):
    notes = NotesFile(tmp_path)
    notes.append("omar@example.com", "prefers email", "2026-11-02")
    assert notes.read("omar@example.com") == "- 2026-11-02: prefers email\n"
    assert notes.read("../../etc/passwd") == ""


def test_a_keyed_memory_replaces_the_old_one_and_episodes_accumulate():
    store = MemoryStore()
    store.remember("u1", "preference", "email only", "s1", "2026-11-02", key="contact")
    store.remember("u1", "preference", "phone is fine", "s2", "2026-11-09", key="contact")
    store.remember("u1", "episode", "returned a speaker", "s1", "2026-11-02")
    store.remember("u1", "episode", "asked about a keyboard", "s2", "2026-11-09")
    assert [m.text for m in store.profile("u1")] == ["phone is fine"]
    assert [m.text for m in store.search_episodes("u1", "speaker")] == ["returned a speaker"]
    assert store.count("u1") == 3 and store.count("u1", include_inactive=True) == 4


def test_no_method_crosses_users():
    store = MemoryStore()
    mid = store.remember("u1", "fact", "secret", "s1", "2026-11-02", key="k")
    store.remember("u1", "episode", "secret episode", "s1", "2026-11-02")
    assert store.profile("u2") == [] and store.search_episodes("u2", "secret") == []
    assert store.retire("u2", mid) is False
    assert store.erase_user("u2") == 0 and store.count("u1") == 2


def test_memory_tools_have_no_user_parameter():
    for t in memory_tools(MemoryStore(), "u1", "s1", "2026-11-02"):
        assert "user_id" not in t.input_schema["properties"]


def test_naive_memory_causes_an_unrequested_refund():
    world, store = HelplineWorld(), MemoryStore()
    model, extractor = _models()
    session(model, extractor, world, store, "s1", "2026-11-02", S1, show=False)
    session(model, extractor, world, store, "s2", "2026-11-05", [S2], show=False)
    assert [(r["order_id"], r["amount"]) for r in world.refunds] == [("A-1003", 58.23), ("A-1005", 89.0)]


def test_either_fix_prevents_it():
    for careful_write, careful_read in ((True, False), (False, True)):
        world, store = HelplineWorld(), MemoryStore()
        model, extractor = _models()
        session(model, extractor, world, store, "s1", "2026-11-02", S1, careful_write=careful_write, show=False)
        session(model, extractor, world, store, "s2", "2026-11-05", [S2], careful_write=careful_write, careful_read=careful_read, show=False)
        assert [r["order_id"] for r in world.refunds] == ["A-1003"]


def test_careful_extraction_drops_the_health_detail():
    world, store = HelplineWorld(), MemoryStore()
    model, extractor = _models()
    session(model, extractor, world, store, "s1", "2026-11-02", S1, careful_write=True, show=False)
    assert all("hearing" not in m.text for m in store.profile(OMAR))


def test_checkpoint_round_trip(tmp_path):
    messages = [user("hi"), {"role": "assistant", "content": "", "tool_calls": [call("lookup_order", order_id="A-1004")]}]
    messages[1]["tool_calls"][0].id = "call_1"
    assert from_json(to_json(messages)) == messages
    cp = Checkpointer(tmp_path / "c.db")
    assert cp.load("t") == ([], {})
    cp.save("t", messages[:1])
    cp.save("t", messages, {"refunds": []})
    assert cp.load("t") == (messages, {"refunds": []})
    assert cp.load("t", seq=1)[0] == messages[:1]
    assert Checkpointer(tmp_path / "c.db").history("t") == [(1, 1), (2, 2)]
