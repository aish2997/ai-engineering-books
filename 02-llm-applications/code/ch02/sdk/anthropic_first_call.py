"""The Helpline shipping question with the Anthropic Python SDK.

Written from Anthropic's documentation (checked 1 December 2026). NOT executed
for this book: it needs `pip install anthropic` and an API key in the
ANTHROPIC_API_KEY environment variable.
"""

import anthropic

from ch02.helpline import SYSTEM

MODEL = "claude-opus-5-5"
QUESTION = "How long does standard shipping take?"

client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY from the environment


def one_call() -> None:
    response = client.messages.create(
        model=MODEL,
        max_tokens=16000,
        system=SYSTEM,
        messages=[{"role": "user", "content": QUESTION}],
    )
    # `content` is a list of blocks; the answer is in the blocks of type "text".
    text = "".join(block.text for block in response.content if block.type == "text")
    print(text)
    print(response.stop_reason)  # "end_turn", "max_tokens", "refusal", ...
    print(response.usage.input_tokens, response.usage.output_tokens)


def two_turns() -> None:
    messages = [{"role": "user", "content": QUESTION}]
    first = client.messages.create(model=MODEL, max_tokens=16000, system=SYSTEM, messages=messages)
    # Append the whole content list, not only its text, then the next question.
    messages.append({"role": "assistant", "content": first.content})
    messages.append({"role": "user", "content": "And express?"})
    second = client.messages.create(model=MODEL, max_tokens=16000, system=SYSTEM, messages=messages)
    print("".join(block.text for block in second.content if block.type == "text"))


def streamed() -> None:
    with client.messages.stream(
        model=MODEL,
        max_tokens=64000,
        system=SYSTEM,
        messages=[{"role": "user", "content": QUESTION}],
    ) as stream:
        for text in stream.text_stream:
            print(text, end="", flush=True)
        final = stream.get_final_message()  # the full message: stop_reason and usage
    print()
    print(final.stop_reason, final.usage.output_tokens)


def with_error_handling() -> None:
    try:
        response = client.messages.create(
            model=MODEL,
            max_tokens=16000,
            system=SYSTEM,
            messages=[{"role": "user", "content": QUESTION}],
        )
    except anthropic.BadRequestError as e:  # 400: malformed request, or the prompt is too long
        print(f"Bad request: {e.message}")
    except anthropic.AuthenticationError:  # 401: missing or invalid key
        print("Invalid API key")
    except anthropic.RateLimitError as e:  # 429
        retry_after = int(e.response.headers.get("retry-after", "60"))
        print(f"Rate limited. Retry after {retry_after}s.")
    except anthropic.APIStatusError as e:  # everything else with a status code, including 500 and 529
        print(f"API error {e.status_code}: {e.message}")
    except anthropic.APIConnectionError:  # the request never got an HTTP response
        print("Network error")
    else:
        if response.stop_reason == "refusal":
            print("The model declined this request.")


if __name__ == "__main__":
    one_call()
