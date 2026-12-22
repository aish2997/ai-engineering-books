"""Get a validated object out of a model: parse, validate, and repair on failure."""

from __future__ import annotations

from typing import Callable, TypeVar

from pydantic import BaseModel, ValidationError

from common import Message, Model, assistant, user

T = TypeVar("T", bound=BaseModel)


class StructuredOutputError(Exception):
    """The model did not produce a valid object within the allowed attempts."""


class TruncatedOutput(StructuredOutputError):
    """The reply hit the output limit, so the JSON is cut off."""


def extract_json(text: str) -> str:
    """Return the outermost {...} in the reply, dropping any prose or code fence around it."""
    start, end = text.find("{"), text.rfind("}")
    return text[start : end + 1] if 0 <= start < end else text


def describe(error: ValidationError) -> str:
    """Turn a Pydantic error into the short list we send back to the model."""
    lines = []
    for e in error.errors():
        where = ".".join(str(part) for part in e["loc"]) or "(whole reply)"
        lines.append(f"- {where}: {e['msg']}")
    return "\n".join(lines)


def ask_structured(
    model: Model,
    prompt: str,
    schema: type[T],
    system: str = "",
    max_attempts: int = 3,
    log: Callable[[str], None] = lambda line: None,
) -> T:
    """Ask for `schema`; on a validation error send the error back, up to `max_attempts` calls."""
    messages: list[Message] = [user(prompt)]
    for attempt in range(1, max_attempts + 1):
        reply = model.chat(messages, system=system)
        if reply.stop_reason == "max_tokens":
            raise TruncatedOutput("reply hit the output limit; raise max_tokens or split the input")
        try:
            value = schema.model_validate_json(extract_json(reply.text))
            log(f"attempt {attempt}: valid")
            return value
        except ValidationError as error:
            problems = describe(error)
            log(f"attempt {attempt}: invalid\n{problems}")
            messages.append(assistant(reply))
            messages.append(
                user(
                    "Your reply did not match the schema. Problems:\n"
                    f"{problems}\n"
                    "Reply again with the complete corrected JSON object and nothing else."
                )
            )
    raise StructuredOutputError(f"no valid {schema.__name__} after {max_attempts} attempts")
