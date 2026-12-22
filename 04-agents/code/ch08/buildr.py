"""Buildr with a sandbox: the agent writes code, runs it, reads the result and repairs it.

The tools talk to a sandbox through four methods (write_file, read_file,
list_files, run), so the local sandbox and a remote one are interchangeable.
"""

from __future__ import annotations

import re
import sys
from typing import Protocol, Sequence

from agentkit import Tool, ToolError, tool
from common import Message, ScriptedModel, ToolCall, ToolSpec, call

from .sandbox import ExecResult

TEST_SECONDS = 3.0  # wall-clock limit for one test run

SYSTEM_PROMPT = """You are Buildr, an agent that edits a web app from chat instructions.
Your code runs in a sandbox with no network. Write a test for each change and run the tests.
If a run fails or times out, read the error, fix the code and run again. Stop when the tests pass."""

TASK = (
    "Add tag pages to the blog. I need slugify(text) in blog/text.py that turns a tag such as 'C++ & Rust!' into a URL slug "
    "(lower-case letters and digits, single hyphens between words), and page_count(total, size) in blog/pages.py for the pagination. "
    "Then tell me how many tag pages there will be."
)

PROJECT: dict[str, str] = {
    "blog/__init__.py": "",
    "blog/posts.py": '''"""Posts for the blog. In the real app these come from a database."""

POSTS = [
    {"title": "Shipping our first agent", "tags": ["AI Agents", "Launch Notes"]},
    {"title": "Why we rewrote the editor", "tags": ["Engineering", "C++ & Rust!"]},
    {"title": "A sandbox for generated code", "tags": ["AI Agents", "Security"]},
    {"title": "Pricing, explained", "tags": ["Launch Notes"]},
    {"title": "What 10,000 builds taught us", "tags": ["Engineering", "Machine  Learning"]},
    {"title": "Faster previews", "tags": ["Engineering"]},
]


def posts_with_tag(tag: str) -> list[dict]:
    return [post for post in POSTS if tag in post["tags"]]
''',
    "tests/__init__.py": "",
    "tests/test_posts.py": '''from blog.posts import posts_with_tag


def test_posts_with_tag():
    assert [p["title"] for p in posts_with_tag("Security")] == ["A sandbox for generated code"]
''',
}


class Sandbox(Protocol):
    def write_file(self, relative: str, text: str) -> None: ...
    def read_file(self, relative: str) -> str: ...
    def list_files(self) -> list[str]: ...
    def run(self, argv: list[str], wall_seconds: float | None = None) -> ExecResult: ...


class BuildrWorld:
    """The blog project loaded into a sandbox, and the agent's five tools."""

    def __init__(self, sandbox: Sandbox, python: str = sys.executable) -> None:
        self.sandbox = sandbox
        self.python = python  # the interpreter inside the sandbox
        for name, text in PROJECT.items():
            sandbox.write_file(name, text)

    def read_file(self, path: str) -> str:
        try:
            return self.sandbox.read_file(path)
        except (FileNotFoundError, PermissionError) as exc:
            raise ToolError(f"cannot read {path}: {type(exc).__name__}") from exc

    def search(self, query: str) -> str:
        hits = []
        for name in self.sandbox.list_files():
            for number, line in enumerate(self.sandbox.read_file(name).splitlines(), start=1):
                if query.lower() in line.lower():
                    hits.append(f"{name}:{number}: {line.strip()[:100]}")
        return "\n".join(hits[:20]) or f"no matches for {query!r}"

    def edit_file(self, path: str, old: str, new: str) -> str:
        try:
            text = self.sandbox.read_file(path) if path in self.sandbox.list_files() else ""
            if old == "" and text == "":
                self.sandbox.write_file(path, new)
                return f"ok: created {path}"
            if text.count(old) != 1 or old == "":
                raise ToolError(f"`old` must occur exactly once in {path}; read the file and copy the text exactly")
            self.sandbox.write_file(path, text.replace(old, new))
        except PermissionError as exc:
            raise ToolError(str(exc)) from exc
        return f"ok: updated {path}"

    def run_tests(self) -> str:
        result = self.sandbox.run([self.python, "-m", "pytest", "-q", "--tb=short", "-p", "no:cacheprovider"], wall_seconds=TEST_SECONDS)
        text = result.as_text(TEST_SECONDS)
        return re.sub(r" in \d+\.\d+s", "", text)  # timings vary between runs and help nobody

    def run_python(self, code: str) -> str:
        return self.sandbox.run([self.python, "-c", code], wall_seconds=TEST_SECONDS).as_text(TEST_SECONDS)

    def tools(self) -> list[Tool]:
        return [
            tool(self.read_file, description="Read a file in the project. Paths are relative to the project root."),
            tool(self.search, description="Find a string in the project's files. Returns path:line: text."),
            tool(self.edit_file, description="Replace `old` with `new` in a file; `old` must occur exactly once. To create a new file pass old=''."),
            tool(self.run_tests, description=f"Run the test suite in the sandbox. Limited to {TEST_SECONDS:g} seconds."),
            tool(self.run_python, description=f"Run a Python snippet in the sandbox, from the project root. Limited to {TEST_SECONDS:g} seconds. Files persist between calls; variables do not."),
        ]


# --- the scripted agent ------------------------------------------------------

SLUG_V1 = 'def slugify(text: str) -> str:\n    """A URL slug: lower-case, hyphens between words."""\n    return text.lower().replace(" ", "-")\n'
SLUG_V2 = 'import re\n\n\ndef slugify(text: str) -> str:\n    """A URL slug: lower-case letters and digits, single hyphens between words."""\n    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")\n'
TEST_TEXT = '''from blog.text import slugify


def test_words_are_joined_with_hyphens():
    assert slugify("Launch Notes") == "launch-notes"


def test_extra_spaces_collapse():
    assert slugify("  Machine  Learning ") == "machine-learning"


def test_punctuation_is_dropped():
    assert slugify("C++ & Rust!") == "c-rust"
'''
PAGES_V1 = '''def page_count(total: int, size: int = 10) -> int:
    """How many pages `total` items need at `size` per page."""
    pages = 0
    while total > 0:
        pages += 1
        total - size
    return pages
'''
TEST_PAGES = '''from blog.pages import page_count


def test_page_count_rounds_up():
    assert page_count(25, 10) == 3


def test_no_items_no_pages():
    assert page_count(0, 10) == 0
'''
COUNT_TAGS = 'from blog.posts import POSTS\nfrom blog.text import slugify\nslugs = sorted({slugify(tag) for post in POSTS for tag in post["tags"]})\nprint(len(slugs), "tag pages:", ", ".join(slugs))'

# (tool call, only_if_failing). A step marked True is a repair: the agent
# takes it only when the latest test run did not pass.
PLAN: list[tuple[ToolCall, bool]] = [
    (call("read_file", path="blog/posts.py"), False),
    (call("edit_file", path="blog/text.py", old="", new=SLUG_V1), False),
    (call("edit_file", path="tests/test_text.py", old="", new=TEST_TEXT), False),
    (call("run_tests"), False),
    (call("edit_file", path="blog/text.py", old=SLUG_V1, new=SLUG_V2), True),
    (call("run_tests"), True),
    (call("edit_file", path="blog/pages.py", old="", new=PAGES_V1), False),
    (call("edit_file", path="tests/test_pages.py", old="", new=TEST_PAGES), False),
    (call("run_tests"), False),
    (call("edit_file", path="blog/pages.py", old="        total - size\n", new="        total -= size\n"), True),
    (call("run_tests"), True),
    (call("run_python", code=COUNT_TAGS), False),
]


def buildr_model() -> ScriptedModel:
    """A scripted Buildr that writes two bugs and repairs each when the sandbox reports it.

    The first drafts are fixed in advance. The repairs are conditional: the
    script takes a repair step only if the latest test result shows a failure
    or a timeout, which it reads from the conversation as a live model would.
    """
    position = {"next": 0}

    def tests_failing(messages: Sequence[Message]) -> bool:
        runs = [m["content"] for m in messages if m["role"] == "tool" and m["name"] == "run_tests"]
        return bool(runs) and not runs[-1].startswith("exit code 0")

    def policy(messages: Sequence[Message], system: str, tools: Sequence[ToolSpec]) -> ToolCall | str:
        while position["next"] < len(PLAN):
            step, only_if_failing = PLAN[position["next"]]
            position["next"] += 1
            if not only_if_failing or tests_failing(messages):
                return step
        last = str(messages[-1]["content"]).splitlines()[-1]
        return f"Done. slugify and page_count are in, with tests, and the suite passes. There will be {last}."

    return ScriptedModel(policy, name="scripted-buildr")
