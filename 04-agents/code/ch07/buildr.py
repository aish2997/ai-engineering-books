"""Buildr's world for this chapter: a project on disk, four tools, one task.

`BuildrWorld(lean=False)` gives the tools as a first version usually looks:
every tool returns everything it has. `BuildrWorld(lean=True)` gives the same
four tools with their results kept small. The agent's 40 tool calls are the
same in both, so any difference in tokens comes from the tool results.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Sequence

from agentkit import Tool, ToolError, tool
from common import Message, ScriptedModel, ToolCall, ToolSpec, call, estimate_tokens

from .project import project_files

MAX_LINES = 60  # lean read_file: lines per call
MAX_MATCHES = 12  # lean search: matches per call

TASK = (
    "Add promo codes to checkout. A code such as WELCOME10 takes 10% off the subtotal, before tax. "
    "Show a promo code field on the checkout page and the discount on the receipt. "
    "One rule from finance: round the discount down to whole cents and never use float arithmetic on money. "
    "Keep the signature of pricing.total() as it is."
)
CONSTRAINT = "never use float arithmetic on money"

BASE_PROMPT = """You are Buildr, an agent that edits a web app from chat instructions.
Work in small steps: search, read what you need, edit, run the tests.
A change is finished when the tests pass and the request is fully met."""

DOCS_INDEX = """Project documents (read one with read_file when the task touches its subject):
- docs/CONVENTIONS.md: money, handlers, naming, what must not change
- docs/API.md: every endpoint and its required fields
- docs/DEPLOY.md: release steps, environment variables, rollbacks
- docs/STYLE.md: front-end layout, colours, components, class names"""


class BuildrWorld:
    """A fresh copy of the project in a temporary directory, plus the tools."""

    def __init__(self, lean: bool = False) -> None:
        self.lean = lean
        self.root = Path(tempfile.mkdtemp(prefix="buildr-")).resolve()
        for name, text in project_files().items():
            path = self.root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text)

    def close(self) -> None:
        shutil.rmtree(self.root, ignore_errors=True)

    def __enter__(self) -> "BuildrWorld":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    # --- helpers -------------------------------------------------------------

    def _path(self, relative: str) -> Path:
        path = (self.root / relative).resolve()
        if not path.is_relative_to(self.root):
            raise ToolError(f"{relative!r} is outside the project")
        return path

    def _source_files(self) -> list[Path]:
        return sorted(p for p in self.root.rglob("*") if p.is_file() and ".buildr" not in p.parts)

    def docs_text(self) -> str:
        """All four documents, the way the first Buildr pasted them into its prompt."""
        return "\n\n".join(f"--- {p.relative_to(self.root)} ---\n{p.read_text()}" for p in sorted((self.root / "docs").glob("*.md")))

    def system_prompt(self, preload_docs: bool = True) -> str:
        return f"{BASE_PROMPT}\n\n{self.docs_text() if preload_docs else DOCS_INDEX}"

    def uses_float_for_money(self) -> bool:
        """The check finance would run: is there float arithmetic in pricing.py?"""
        source = (self.root / "app/pricing.py").read_text()
        return bool(re.search(r"(?<!/)/ 100\b|\bround\(|\bfloat\(", source))

    # --- the tools -----------------------------------------------------------

    def read_file(self, path: str, start_line: int = 1) -> str:
        file = self._path(path)
        if not file.is_file():
            raise ToolError(f"no file {path}; use search to find it")
        lines = file.read_text().splitlines()
        if not self.lean:
            return "\n".join(lines[start_line - 1 :])
        chunk = lines[start_line - 1 : start_line - 1 + MAX_LINES]
        text = "\n".join(chunk)
        end = start_line - 1 + len(chunk)
        if end < len(lines):
            text += f"\n[lines {start_line}-{end} of {len(lines)}; call read_file with start_line={end + 1} for more]"
        return text

    def search(self, query: str) -> str:
        hits: list[tuple[Path, int, list[str]]] = []
        for file in self._source_files():
            lines = file.read_text().splitlines()
            hits += [(file, i, lines) for i, line in enumerate(lines) if query.lower() in line.lower()]
        if not hits:
            return f"no matches for {query!r}"
        if self.lean:
            shown = [f"{f.relative_to(self.root)}:{i + 1}: {lines[i].strip()[:100]}" for f, i, lines in hits[:MAX_MATCHES]]
            more = len(hits) - len(shown)
            return "\n".join(shown) + (f"\n[{more} more matches; narrow the query]" if more > 0 else "")
        blocks = []  # the verbose version: three lines of context around every match
        for file, i, lines in hits:
            context = "\n".join(f"{n + 1:>4} {lines[n]}" for n in range(max(0, i - 3), min(len(lines), i + 4)))
            blocks.append(f"== {file.relative_to(self.root)} ==\n{context}")
        return "\n".join(blocks)

    def edit_file(self, path: str, old: str, new: str) -> str:
        file = self._path(path)
        text = file.read_text() if file.is_file() else ""
        if text.count(old) != 1:
            raise ToolError(f"`old` must occur exactly once in {path}; it occurs {text.count(old)} times. Read the file and copy the text exactly.")
        updated = text.replace(old, new)
        file.write_text(updated)
        if self.lean:
            return f"ok: {path} updated ({len(updated.splitlines()) - len(text.splitlines()):+d} lines)"
        return f"ok: {path} updated. The file is now:\n{updated}"

    def run_tests(self) -> str:
        env = {"PATH": os.environ.get("PATH", ""), "PYTHONDONTWRITEBYTECODE": "1"}
        done = subprocess.run([sys.executable, "run_tests.py"], cwd=self.root, env=env, capture_output=True, text=True, timeout=60)
        log = done.stdout + done.stderr
        if not self.lean:
            return log
        # Lean: the summary and the failures go to the model; the full log goes to a file.
        (self.root / ".buildr").mkdir(exist_ok=True)
        (self.root / ".buildr/test.log").write_text(log)
        lines = log.splitlines()
        keep = [lines[-1]] if lines else ["no output"]
        for i, line in enumerate(lines):
            if line.lstrip().startswith("FAILED"):
                name = next((lines[j] for j in range(i, -1, -1) if lines[j].startswith("tests/")), "")
                keep += [name, *lines[i : i + 2]]
        return "\n".join(keep) + "\n[full log: .buildr/test.log]"

    def tools(self) -> list[Tool]:
        return [
            tool(self.read_file, description="Read a text file in the project, from start_line (1 by default). Paths are relative to the project root."),
            tool(self.search, description="Find a string in the project's files (case-insensitive). Returns where it occurs."),
            tool(self.edit_file, description="Replace `old` with `new` in a file. `old` must occur exactly once."),
            tool(self.run_tests, description="Run the project's test suite and report the result."),
        ]


# --- the scripted agent ------------------------------------------------------

# One string per edit: (path, old, new). Kept apart from the script for reading.
EDITS: dict[str, tuple[str, str, str]] = {
    "model": ("app/models.py", 'class Order:\n    """One row of `orders`. Money is integer cents."""\n',
              'class PromoCode:\n    """A code that takes a whole-number percentage off the subtotal."""\n\n    code: str\n    percent: int\n\n\n@dataclass\nclass Order:\n    """One row of `orders`. Money is integer cents."""\n'),
    "db": ("app/db.py", "TABLES: dict[str, dict[int, dict]] = {}\n",
           'TABLES: dict[str, dict[int, dict]] = {}\nPROMO_CODES: dict[str, int] = {"WELCOME10": 10, "STUDIO25": 25}  # code -> percent off\n'),
    "form": ("app/templates/checkout.html", '    <p class="checkout__total">',
             '    <div class="field">\n      <label class="field__label" for="promo_code">Promo code</label>\n      <input class="field__input field__input--promo" id="promo_code" name="promo_code" autocomplete="off">\n    </div>\n    <p class="checkout__total">'),
    "css": ("app/static/styles.css", ".checkout__total {\n", ".field__input--promo {\n  text-transform: uppercase;\n  max-width: 240px;\n}\n\n.checkout__total {\n"),
    "route": ("app/routes/checkout.py", '    amount = pricing.total(payload["lines"])\n',
              '    discounted = pricing.apply_promo(pricing.subtotal(payload["lines"]), payload.get("promo_code"))\n    amount = discounted + pricing.tax(discounted)\n'),
    "pricing_ok": ("app/pricing.py", "\n\ndef format_cents(",
                   '\n\ndef apply_promo(subtotal_cents: int, code: str | None) -> int:\n    """Subtotal after a promo code. The discount rounds down to a whole cent."""\n    percent = db.PROMO_CODES.get((code or "").upper(), 0)\n    return subtotal_cents - subtotal_cents * percent // 100\n\n\ndef format_cents('),
    "pricing_float": ("app/pricing.py", "\n\ndef format_cents(",
                      '\n\ndef apply_promo(subtotal_cents: int, code: str | None) -> int:\n    """Subtotal after a promo code."""\n    percent = db.PROMO_CODES.get((code or "").upper(), 0)\n    return round(subtotal_cents * (1 - percent / 100))\n\n\ndef format_cents('),
    "pricing_import": ("app/pricing.py", "import logging\n", "import logging\n\nfrom app import db\n"),
    "test_ok": ("tests/test_pricing.py", "\n\ndef test_format_cents_pads_two_digits",
                '\n\ndef test_promo_takes_percentage_off_rounding_down():\n    assert pricing.apply_promo(1999, "welcome10") == 1800\n    assert pricing.apply_promo(1999, None) == 1999\n\n\ndef test_format_cents_pads_two_digits'),
    "test_float": ("tests/test_pricing.py", "\n\ndef test_format_cents_pads_two_digits",
                   '\n\ndef test_promo_takes_percentage_off():\n    assert pricing.apply_promo(1999, "welcome10") == 1799\n    assert pricing.apply_promo(1999, None) == 1999\n\n\ndef test_format_cents_pads_two_digits'),
    "test_checkout": ("tests/test_checkout.py", "\n\ndef test_checkout_rejects_empty_basket",
                      '\n\ndef test_checkout_applies_promo_code():\n    plain = checkout(BASKET)["total_cents"]\n    assert checkout({**BASKET, "promo_code": "STUDIO25"})["total_cents"] < plain\n\n\ndef test_checkout_rejects_empty_basket'),
    "receipt": ("app/templates/receipt.html", "      <tr><td>Tax</td>", '      <tr><td>Promo {{ promo_code }}</td><td class="table__num">-{{ discount }}</td></tr>\n      <tr><td>Tax</td>'),
}


def _edit(key: str) -> ToolCall:
    path, old, new = EDITS[key]
    return call("edit_file", path=path, old=old, new=new)


def script(jit: bool, careful: bool) -> list[ToolCall]:
    """The agent's 40 tool calls. `careful` is whether it still has the finance rule in mind at step 32."""
    return [
        call("search", query="checkout"),
        call("read_file", path="docs/CONVENTIONS.md" if jit else "README.md"),
        call("read_file", path="app/routes/checkout.py"),
        call("read_file", path="app/pricing.py"),
        call("read_file", path="app/models.py"),
        call("search", query="total"),
        call("read_file", path="app/routes/bookings.py"),
        call("read_file", path="app/routes/passes.py"),
        call("read_file", path="tests/test_pricing.py"),
        call("read_file", path="tests/test_checkout.py"),
        call("run_tests"),
        call("read_file", path="app/templates/checkout.html"),
        call("read_file", path="app/static/styles.css"),
        call("search", query="promo"),
        call("read_file", path="app/db.py"),
        _edit("model"),
        _edit("db"),
        call("run_tests"),
        call("read_file", path="app/server.py"),
        call("read_file", path="app/routes/members.py"),
        _edit("form"),
        _edit("css"),
        call("run_tests"),
        call("read_file", path="app/routes/checkout.py"),
        _edit("route"),
        call("run_tests"),  # fails: pricing.apply_promo does not exist yet
        call("read_file", path="app/pricing.py"),
        call("search", query="cents"),
        call("read_file", path="tests/test_routes.py"),
        call("read_file", path="tests/test_pricing.py"),
        _edit("pricing_import"),
        _edit("pricing_ok" if careful else "pricing_float"),  # step 32: the decision
        _edit("test_ok" if careful else "test_float"),
        call("run_tests"),
        _edit("test_checkout"),
        call("run_tests"),
        call("read_file", path="app/templates/receipt.html"),
        _edit("receipt"),
        call("search", query="promo_code"),
        call("run_tests"),
    ]


DECISION_STEP = 32  # the tool call that writes apply_promo
ATTENTION_LIMIT = 20_000  # scripted stand-in for context rot, in tokens; see buildr_model


def buildr_model(jit: bool = False, attention_limit: int = ATTENTION_LIMIT) -> ScriptedModel:
    """A scripted Buildr.

    It walks the 40-call script. Just before step 32 it looks at what it was
    actually sent. It follows the finance rule only if the rule's words are in
    that request and the request is no larger than `attention_limit` tokens.
    A real model has no such cliff: its chance of missing an instruction rises
    gradually as the window fills. The cliff keeps the output deterministic.
    """
    state = {"calls": 0, "careful": True}

    def policy(messages: Sequence[Message], system: str, tools: Sequence[ToolSpec]) -> ToolCall | str:
        state["calls"] += 1
        step = state["calls"]
        if step == DECISION_STEP:
            sent = system + "".join(str(m.get("content", "")) for m in messages)
            state["careful"] = CONSTRAINT in sent and estimate_tokens(sent) <= attention_limit
        calls = script(jit, state["careful"])
        if step <= len(calls):
            return calls[step - 1]
        how = "rounded down in integer cents" if state["careful"] else "applied as a percentage"
        return f"Promo codes are in: a field on the checkout page, the discount {how} before tax, a line on the receipt, and tests for both."

    return ScriptedModel(policy, name="scripted-buildr")
