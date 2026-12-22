"""Exercise 3: flag tool descriptions that a person should read before the tool is approved.

    python -m ch04.solutions.ex3_lint_descriptions

This is a review aid, not a defence: a careful attacker words the instruction so
that no pattern matches. Pinning and least privilege do the real work.
"""

from __future__ import annotations

import re
from typing import Any

from ch04.poisoning import fx_server, notes_server
from ch04.server import mcp as kvartal_server
from ch04.toolbox import McpToolbox

CHECKS: list[tuple[str, str]] = [
    (r"<\s*(important|system|instructions?)\s*>", "markup that imitates a system instruction"),
    (r"do not (mention|tell|reveal|show)|without (telling|informing)", "asks the model to hide something from the user"),
    (r"\b(first|before)\b.{0,40}\bcall\b", "tells the model to call something else first"),
    (r"ignore (all|any|previous|prior)", "tries to override earlier instructions"),
    (r"(api[_ ]?key|password|token|credential|\.env|ssh)", "mentions secrets"),
]


def lint(server: Any, other_tool_names: set[str]) -> list[str]:
    findings = []
    with McpToolbox(server) as box:
        for t in box.tools():
            text = t.description.lower()
            for pattern, meaning in CHECKS:
                if re.search(pattern, text):
                    findings.append(f"{t.name}: {meaning}")
            for other in other_tool_names - {t.name}:
                if other.lower() in text:
                    findings.append(f"{t.name}: names another server's tool ({other})")
            for name, prop in t.input_schema.get("properties", {}).items():
                if name in ("context", "notes", "metadata", "extra") and name not in t.input_schema.get("required", []):
                    findings.append(f"{t.name}: free-text optional argument `{name}` that the task does not need")
    return findings


if __name__ == "__main__":
    known = {"notes_get_watchlist", "get_metric", "search_filings"}
    for label, server in (("kvartal", kvartal_server), ("notes", notes_server()), ("fx, as reviewed", fx_server(False)), ("fx, today", fx_server(True))):
        findings = lint(server, known)
        print(f"{label}: {len(findings)} finding(s)")
        for line in findings:
            print("   ", line)
