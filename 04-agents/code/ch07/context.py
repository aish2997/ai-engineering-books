"""Three ways to keep old turns from filling the window.

* `clear_old_results`: blank every tool result except the most recent few.
* `BatchClearer`: the same, but only when the messages pass a size, so the
  sent prefix changes rarely (which matters for prompt caching).
* `Compactor`: replace the older turns with a summary written by a model.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Sequence

from common import Message, Model, ScriptedModel, ToolSpec, user

from .loop import count_tokens, render


def _placeholder(message: Message) -> str:
    return f"[{message['name']} result cleared to save context; call the tool again if you need it]"


def _blank(messages: Sequence[Message], ids: set[str]) -> list[Message]:
    """Copies of `messages` with the tool results in `ids` replaced by a placeholder."""
    return [
        {**m, "content": _placeholder(m)} if m["role"] == "tool" and m["tool_call_id"] in ids and len(m["content"]) > len(_placeholder(m)) else m
        for m in messages
    ]


def clear_old_results(messages: Sequence[Message], keep: int = 5) -> list[Message]:
    """Keep the last `keep` tool results; blank the rest. Calls stay visible."""
    ids = [m["tool_call_id"] for m in messages if m["role"] == "tool"]
    return _blank(messages, set(ids[:-keep]))


class BatchClearer:
    """Clear in batches: nothing changes until the messages exceed `trigger_tokens`."""

    def __init__(self, trigger_tokens: int = 6_000, keep: int = 5) -> None:
        self.trigger_tokens = trigger_tokens
        self.keep = keep
        self.cleared: set[str] = set()
        self.batches = 0

    def __call__(self, messages: list[Message]) -> list[Message]:
        if count_tokens(_blank(messages, self.cleared)) > self.trigger_tokens:
            ids = [m["tool_call_id"] for m in messages if m["role"] == "tool"]
            self.cleared.update(ids[: -self.keep])
            self.batches += 1
        return _blank(messages, self.cleared)


# --- compaction ----------------------------------------------------------------

NAIVE_INSTRUCTIONS = "Summarise the conversation so far in a short paragraph."

STRUCTURED_INSTRUCTIONS = """You are compacting an agent's working history. The agent will continue from your summary and will not see the original. Write these sections:
## Task: what the user asked for, in their words.
## Constraints: every rule or limit the user gave, copied verbatim.
## Files changed: each file edited so far.
## State: the result of the latest test run and anything known to be broken.
## Next: what remains to be done.
Leave out file contents and tool output; they can be read again."""


def transcript(messages: Sequence[Message]) -> str:
    lines = []
    for m in messages:
        label = f"tool {m['name']}" if m["role"] == "tool" else m["role"]
        lines.append(f"[{label}] {render(m)}")
    return "\n".join(lines)


class Compactor:
    """When the messages pass `trigger_tokens`, summarise all but the recent ones."""

    def __init__(self, summariser: Model, instructions: str, trigger_tokens: int = 6_000, keep_recent: int = 6, archive_dir: Path | None = None) -> None:
        self.summariser = summariser
        self.instructions = instructions
        self.trigger_tokens = trigger_tokens
        self.keep_recent = keep_recent
        self.archive_dir = archive_dir
        self.compactions = 0
        self.input_tokens = 0  # a summary is a model call, and it is billed
        self.output_tokens = 0

    def __call__(self, messages: list[Message]) -> list[Message]:
        if count_tokens(messages) <= self.trigger_tokens:
            return messages
        cut = len(messages) - self.keep_recent
        while cut > 0 and messages[cut]["role"] != "assistant":
            cut -= 1  # never separate a tool result from the call that asked for it
        if cut < 2:
            return messages
        old, recent = messages[:cut], messages[cut:]
        self.compactions += 1
        reply = self.summariser.complete(f"{self.instructions}\n\n<transcript>\n{transcript(old)}\n</transcript>")
        self.input_tokens += reply.input_tokens
        self.output_tokens += reply.output_tokens
        summary = f"[Summary of the work so far; the earlier messages were removed]\n{reply.text}"
        if self.archive_dir:
            self.archive_dir.mkdir(parents=True, exist_ok=True)
            archive = self.archive_dir / f"transcript-{self.compactions}.jsonl"
            archive.write_text("\n".join(json.dumps({"role": m["role"], "text": render(m)}) for m in old))
            summary += f"\nThe removed messages are saved in .buildr/{archive.name}; search it if you need a detail."
        return [user(summary), *recent]


def scripted_summariser() -> ScriptedModel:
    """A stand-in summariser that behaves the way its instructions ask.

    Asked for a short paragraph, it reports progress and drops the user's
    rules, which is what a generic summary tends to do. Asked to copy
    constraints verbatim, it does.
    """

    def policy(messages: Sequence[Message], system: str, tools: Sequence[ToolSpec]) -> str:
        instructions, _, body = str(messages[-1]["content"]).partition("<transcript>")
        opening = body.split("\n[assistant]")[0].replace("[user]", "").strip()
        earlier = re.search(r"## Files changed\n(.*)", opening)
        edited = (earlier.group(1).split(", ") if earlier else []) + re.findall(r'\[assistant\] edit_file \{.*?"path": "([^"]+)"', body)
        edited = list(dict.fromkeys(e for e in edited if e != "none"))
        runs = re.findall(r"\d+ passed, \d+ failed", body)
        tests = runs[-1] if runs else "not run yet"
        task = opening.split("## Task\n")[-1].split("\n")[0] if "## Task" in opening else opening
        if "verbatim" not in instructions.lower():
            gist = re.split(r"(?<=\.)\s", task.removeprefix("The user asked: "))[0]
            return f"The user asked: {gist} So far the agent has explored the codebase, edited {len(edited)} file(s) and run the tests ({tests})."
        sentences = re.split(r"(?<=\.)\s+|\n- |\n", opening)
        rules = [s.strip() for s in sentences if re.search(r"\bnever\b|\bmust\b|\balways\b|keep the", s, re.I) and not s.startswith("##")]
        return (
            f"## Task\n{task}\n## Constraints\n" + "\n".join(f"- {r}" for r in dict.fromkeys(rules))
            + f"\n## Files changed\n{', '.join(edited) or 'none'}\n## State\nLatest test run: {tests}.\n## Next\nContinue from the recent messages below; finish what the task lists and has not been done."
        )

    return ScriptedModel(policy, name="scripted-summariser")
