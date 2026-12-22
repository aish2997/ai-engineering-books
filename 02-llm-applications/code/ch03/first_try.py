"""Version 1 of the prompt, tried on the single question the team happened to pick.

    python -m ch03.first_try
"""

from common import get_model

from .scripted_helpline import scripted_helpline
from .templates import load

QUESTION = "I dropped my phone and the screen cracked. Can I get it refunded under the warranty?"

if __name__ == "__main__":
    template = load("refund", 1)
    system, user = template.render(question=QUESTION)
    print("--- system prompt ---")
    print(system)
    print("--- user message ---")
    print(user)
    print("--- reply ---")
    print(get_model(scripted_helpline()).complete(user, system=system).text)
