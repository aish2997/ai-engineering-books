"""Exercise 2: keep the always-loaded profile inside a token budget.

Run from the code/ folder:  python -m ch06.solutions.ex2_profile_budget
"""

from common import estimate_tokens

from ..memory import Memory, MemoryStore


def within_budget(profile: list[Memory], budget: int) -> tuple[list[Memory], list[Memory]]:
    """Preferences before facts, newest first, until the budget is spent. Returns (loaded, left out)."""
    ranked = sorted(profile, key=lambda m: (m.kind != "preference", -m.id))
    loaded, left_out, used = [], [], 0
    for m in ranked:
        cost = estimate_tokens(m.line())
        if used + cost <= budget:
            loaded.append(m)
            used += cost
        else:
            left_out.append(m)
    return loaded, left_out


def main() -> None:
    store = MemoryStore()
    user = "lin@example.com"
    store.remember(user, "fact", "Owns a mechanical keyboard and a webcam bought in October 2026.", "s1", "2026-10-20", key="owns")
    store.remember(user, "preference", "Wants order updates by text message.", "s1", "2026-10-20", key="updates")
    store.remember(user, "fact", "Works from home; deliveries can be left with the neighbour at number 33.", "s2", "2026-10-25", key="delivery")
    store.remember(user, "preference", "Prefers short answers without pleasantries.", "s3", "2026-11-01", key="style")
    for budget in (200, 60):
        loaded, left_out = within_budget(store.profile(user), budget)
        print(f"budget {budget}: loaded {[m.key for m in loaded]}, left for search {[m.key for m in left_out]}")


if __name__ == "__main__":
    main()
