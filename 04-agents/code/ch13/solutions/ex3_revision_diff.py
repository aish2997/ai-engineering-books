"""Exercise 3: when an amended filing arrives, tell the analyst what changed since the earlier draft.

Run from the code/ folder:  python -m ch13.solutions.ex3_revision_diff
"""

from ..filing_agent import REQUIRED, fmt
from ..run_events import load_events
from ..worker import handle


def revision_note(old: dict, new: dict) -> str:
    changes = [f"{n} {fmt(old['figures'][n]['value'])} -> {fmt(new['figures'][n]['value'])}"
               for n in REQUIRED if old["figures"][n]["value"] != new["figures"][n]["value"]]
    if not changes:
        return "REVISION: no figures changed."
    return f"REVISION of the draft from {old['file']}. Changed: {'; '.join(changes)}. Unchanged figures are not repeated."


def main() -> None:
    events = load_events()
    original, amended = handle(events[6]), handle(events[8])
    print(revision_note(original, amended))


if __name__ == "__main__":
    main()
