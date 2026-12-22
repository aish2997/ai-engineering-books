"""The same call with the OpenAI Python SDK (Responses API).

Written from OpenAI's documentation (checked 1 December 2026). NOT executed
for this book: it needs `pip install openai` and an API key in the
OPENAI_API_KEY environment variable.
"""

import openai
from openai import OpenAI

from ch02.helpline import SYSTEM

client = OpenAI()  # reads OPENAI_API_KEY from the environment

try:
    response = client.responses.create(
        model="gpt-6.2-astra",
        instructions=SYSTEM,  # the system prompt
        input=[{"role": "user", "content": "How long does standard shipping take?"}],
        max_output_tokens=16000,
        store=False,  # do not keep the response on OpenAI's side; we manage the history
    )
except openai.APIConnectionError as e:
    print(f"Failed to connect to OpenAI API: {e}")
except openai.RateLimitError as e:
    print(f"OpenAI API request exceeded rate limit: {e}")
except openai.APIError as e:
    print(f"OpenAI API returned an API Error: {e}")
else:
    print(response.output_text)  # all text output joined into one string
    if response.status == "incomplete" and response.incomplete_details.reason == "max_output_tokens":
        print("Ran out of tokens")
    print(response.usage.input_tokens, response.usage.output_tokens)
    print(response.usage.input_tokens_details.cached_tokens)  # part of input_tokens, billed at the cached rate
