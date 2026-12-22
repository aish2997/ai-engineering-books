"""Ways to decide which part of a stored conversation goes into the next request.

Every strategy has `build(system, history) -> Request`. `history` is the full
stored conversation and is never modified here.
"""

from __future__ import annotations

from typing import Sequence

from common import Message, Model, ScriptedModel, get_model

from ch07.chat import LABEL_RE, ORDER_RE, Request, message_text, message_tokens


def split_turns(history: Sequence[Message]) -> list[list[Message]]:
    """Group messages into turns. A turn starts at a user message and includes
    the assistant's reply and any tool calls and tool results in between."""
    turns: list[list[Message]] = []
    for m in history:
        if m["role"] == "user" or not turns:
            turns.append([])
        turns[-1].append(m)
    return turns


def turn_tokens(turn: Sequence[Message]) -> int:
    return sum(message_tokens(m) for m in turn)


def newest_turns_within(turns: Sequence[list[Message]], budget: int) -> int:
    """Index of the first turn to keep so the kept turns fit in `budget` tokens.
    The newest turn is always kept, even if it is over budget by itself."""
    used, start = 0, len(turns) - 1
    for i in range(len(turns) - 1, -1, -1):
        used += turn_tokens(turns[i])
        if used > budget and i != len(turns) - 1:
            break
        start = i
    return start


def flatten(turns: Sequence[list[Message]]) -> list[Message]:
    return [m for turn in turns for m in turn]


class Full:
    """No trimming: send everything, every time."""

    name = "full history"

    def build(self, system: str, history: Sequence[Message]) -> Request:
        return Request([system], list(history))


class LastMessages:
    """Naive trimming by message count. Cuts wherever the count lands."""

    def __init__(self, n: int = 21) -> None:
        self.n = n
        self.name = f"last {n} messages"

    def build(self, system: str, history: Sequence[Message]) -> Request:
        return Request([system], list(history[-self.n:]))


class TokenWindow:
    """A sliding window: the newest whole turns that fit in a token budget."""

    def __init__(self, budget: int = 600) -> None:
        self.budget = budget
        self.name = f"token window ({budget})"

    def build(self, system: str, history: Sequence[Message]) -> Request:
        turns = split_turns(history)
        return Request([system], flatten(turns[newest_turns_within(turns, self.budget):]))


def find_pins(history: Sequence[Message]) -> list[str]:
    """Facts that code can recognise by pattern: here, order numbers the customer typed."""
    seen: list[str] = []
    for m in history:
        if m["role"] == "user":
            for order_id in ORDER_RE.findall(m["content"]):
                if order_id not in seen:
                    seen.append(order_id)
    return seen


class PinnedWindow(TokenWindow):
    """The token window, plus a block of pinned facts that is never trimmed."""

    def __init__(self, budget: int = 600) -> None:
        super().__init__(budget)
        self.name = "window + pinned facts"

    def build(self, system: str, history: Sequence[Message]) -> Request:
        request = super().build(system, history)
        pins = find_pins(history)
        if pins:
            request.system.append("Facts from earlier in this conversation (always current):\n"
                                  f"- Order numbers the customer has given, oldest first: {', '.join(pins)}")
        return request


class ChunkedWindow:
    """A window that trims rarely and in large steps.

    When the kept turns exceed `high` tokens, drop the oldest turns until at
    most `low` remain. Between trims the start of the prompt does not move.
    """

    def __init__(self, high: int = 800, low: int = 400) -> None:
        self.high, self.low = high, low
        self.start = 0  # index of the first kept turn
        self.name = f"chunked window ({low}-{high})"

    def build(self, system: str, history: Sequence[Message]) -> Request:
        turns = split_turns(history)
        if sum(turn_tokens(t) for t in turns[self.start:]) > self.high:
            self.start = max(self.start, newest_turns_within(turns, self.low))
        return Request([system], flatten(turns[self.start:]))


SUMMARY_PROMPT = """You maintain a running summary of a customer support conversation.
You are given the summary so far and the next part of the transcript.
Write an updated summary in at most 80 words. Plain prose."""

NOTE_PROMPT = """You maintain a memory note for a customer support conversation.
You are given the note so far and the next part of the transcript.
Return the updated note as a short bulleted list of facts and decisions.
Copy every identifier (order numbers, codes, amounts, dates) exactly as written.
Keep every line of the existing note unless the transcript changes it."""


def transcript(turns: Sequence[list[Message]]) -> str:
    label = {"user": "Customer", "assistant": "Assistant", "tool": "Tool result"}
    lines = [f"{label[m['role']]}: {message_text(m)}" for turn in turns for m in turn if message_text(m).strip()]
    return "\n".join(lines)


class FoldingWindow:
    """Keep recent turns word for word; fold older turns into a text kept in
    its own system block. Used for both the summary and the memory note."""

    def __init__(self, summariser: Model, prompt: str, heading: str, name: str,
                 high: int = 600, low: int = 300) -> None:
        self.summariser, self.prompt, self.heading, self.name = summariser, prompt, heading, name
        self.high, self.low = high, low
        self.text = ""          # the summary or note so far
        self.folded = 0         # number of turns already folded into it
        self.calls = 0
        self.overhead_input = 0   # tokens spent on summariser calls
        self.overhead_output = 0

    def build(self, system: str, history: Sequence[Message]) -> Request:
        turns = split_turns(history)
        live = turns[self.folded:]
        if sum(turn_tokens(t) for t in live) > self.high:
            keep_from = self.folded + newest_turns_within(live, self.low)
            self._fold(turns[self.folded:keep_from])
            self.folded = keep_from
        blocks = [system] + ([f"{self.heading}\n{self.text}"] if self.text else [])
        return Request(blocks, flatten(turns[self.folded:]))

    def _fold(self, old_turns: Sequence[list[Message]]) -> None:
        prompt = f"So far:\n{self.text or '(nothing yet)'}\n\nNext part of the transcript:\n{transcript(old_turns)}"
        reply = self.summariser.complete(prompt, system=self.prompt)
        self.text = reply.text
        self.calls += 1
        self.overhead_input += reply.input_tokens
        self.overhead_output += reply.output_tokens


def scripted_summariser() -> Model:
    """Stands in for the model that writes summaries and memory notes.

    Asked for a prose summary, it keeps the gist and the main order number and
    drops the label code, the way a short summary drops specifics. Asked for a
    memory note with identifiers copied exactly, it keeps them.
    """

    def policy(messages: Sequence[Message], system: str, tools: Sequence[dict]) -> str:
        text = messages[-1]["content"]
        orders = list(dict.fromkeys(ORDER_RE.findall(text)))
        label = LABEL_RE.search(text)
        opened = "restocking" in text and "$211.65" in text
        if system == NOTE_PROMPT:
            lines = []
            if orders:
                lines.append(f"- Return in progress: order {orders[0]} (Aria Pro wireless headphones, $249.00, delivered 12 November)")
            if opened:
                lines.append("- Box was opened: 15% restocking fee, refund $211.65, needs a human agent's approval")
            if label:
                lines.append(f"- Returns label code: {label.group()}")
            if len(orders) > 1:
                lines.append(f"- Other order discussed: {orders[1]} (processing; customer chose to leave it unchanged)")
            if "speaker" in text.lower():
                lines.append("- Speaker stopped charging after about ten months; customer may open a warranty claim later")
            return "\n".join(lines)
        parts = []
        if orders:
            parts.append(f"The customer is returning order {orders[0]}, a pair of Aria Pro headphones.")
        if opened:
            parts.append("The box was opened, so the 15% restocking fee applies and the refund of $211.65 needs a human agent's approval.")
        if len(orders) > 1:
            parts.append(f"They also asked about order {orders[1]}, which is still processing.")
        parts.append("They asked general questions about shipping, warranty and the returns process.")
        return " ".join(parts)

    return get_model(ScriptedModel(policy, name="summariser-scripted"))


def summary_window(high: int = 600, low: int = 300) -> FoldingWindow:
    return FoldingWindow(scripted_summariser(), SUMMARY_PROMPT, "Summary of the earlier conversation:",
                         "window + summary", high, low)


def memory_note_window(high: int = 600, low: int = 300) -> FoldingWindow:
    return FoldingWindow(scripted_summariser(), NOTE_PROMPT, "Memory note for this conversation:",
                         "window + memory note", high, low)
