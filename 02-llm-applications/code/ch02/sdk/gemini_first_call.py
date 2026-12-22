"""The same call with the Google Gen AI SDK (Interactions API).

Written from Google's documentation (checked 1 December 2026). NOT executed
for this book: it needs `pip install google-genai` and an API key in the
GEMINI_API_KEY environment variable.
"""

from google import genai

from ch02.helpline import SYSTEM

client = genai.Client()  # reads GEMINI_API_KEY (or GOOGLE_API_KEY) from the environment

interaction = client.interactions.create(
    model="gemini-4-hydrogen",
    system_instruction=SYSTEM,
    input="How long does standard shipping take?",
    generation_config={"max_output_tokens": 16000},
    store=False,  # stateless: nothing is kept on Google's side
)
print(interaction.output_text)
print(interaction.status)  # "completed", or "incomplete" when the output limit was hit
print(interaction.usage.total_input_tokens, interaction.usage.total_output_tokens)
