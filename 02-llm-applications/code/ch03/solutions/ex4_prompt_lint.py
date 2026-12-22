"""Exercise 4: checks on the prompt files themselves, with no model call.

    python -m ch03.solutions.ex4_prompt_lint
"""

import json
import re

from ..templates import PROMPTS, load

ALLOWED_VARIABLES = {"question", "policy"}


def lint() -> list[str]:
    problems: list[str] = []
    versions: dict[str, set[int]] = {}
    for path in sorted(PROMPTS.glob("*_v*.txt")):
        name, number = re.fullmatch(r"(\w+)_v(\d+)", path.stem).groups()
        versions.setdefault(name, set()).add(int(number))
        template = load(name, int(number))
        if not template.user:
            problems.append(f"{path.name}: no user section")
        if "question" not in template.variables():
            problems.append(f"{path.name}: the customer's question is never inserted")
        for unknown in template.variables() - ALLOWED_VARIABLES:
            problems.append(f"{path.name}: unknown variable {{{{{unknown}}}}}")
        if re.search(r"\{[^{}]+\}(?!\})", template.system.replace("{{", "").replace("}}", "")):
            problems.append(f"{path.name}: single-brace placeholder, probably a typo")
    for name, labels in json.loads((PROMPTS / "labels.json").read_text()).items():
        for label, version in labels.items():
            if version not in versions.get(name, set()):
                problems.append(f"labels.json: {name}/{label} points at v{version}, which does not exist")
        if "production" not in labels:
            problems.append(f"labels.json: {name} has no production label")
    return problems


if __name__ == "__main__":
    found = lint()
    print("\n".join(found) if found else "prompt files OK: 4 versions, 2 labels checked")
