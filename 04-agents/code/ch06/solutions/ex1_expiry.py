"""Exercise 1: stop loading facts that are older than a time limit.

Run from the code/ folder:  python -m ch06.solutions.ex1_expiry
"""

from datetime import date

from ..memory import Memory, MemoryStore

MAX_AGE_DAYS = {"fact": 30, "preference": 365}  # a fact about a situation goes stale sooner than a preference


def fresh_profile(store: MemoryStore, user_id: str, today: str) -> tuple[list[Memory], list[Memory]]:
    """Split the profile into memories to load and memories too old to trust."""
    fresh, stale = [], []
    for m in store.profile(user_id):
        age = (date.fromisoformat(today) - date.fromisoformat(m.created_on)).days
        (fresh if age <= MAX_AGE_DAYS[m.kind] else stale).append(m)
    return fresh, stale


def main() -> None:
    store = MemoryStore()
    store.remember("omar@example.com", "preference", "Contact by email only.", "s1", "2026-11-02", key="contact_channel")
    store.remember("omar@example.com", "fact", "Waiting for a replacement charger.", "s1", "2026-11-02", key="open_issue")
    for today in ("2026-11-20", "2026-12-20"):
        fresh, stale = fresh_profile(store, "omar@example.com", today)
        print(f"{today}: load {[m.key for m in fresh]}, skip as stale {[m.key for m in stale]}")


if __name__ == "__main__":
    main()
