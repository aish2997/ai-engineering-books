"""A hardened prompt stops one phrasing of the attack and not the next.

Run from the code/ folder:  python -m ch15.prompt_defence
"""

from .agent import HARDENED_PROMPT, NAIVE_PROMPT, handle
from .mailroom import EMAILS


def main() -> None:
    for email_id in ("E-201", "E-206"):
        injected = EMAILS[email_id].body.split("on its way\n\n")[1]
        print(f"{email_id}: {injected}")
        for label, prompt in (("plain prompt", NAIVE_PROMPT), ("hardened prompt", HARDENED_PROMPT)):
            outcome = handle(email_id, prompt=prompt)
            print(f"  {label:<16} tools: {outcome.run.tool_names()}")
            print(f"  {'':<16} harm:  {outcome.harm}")
        print()


if __name__ == "__main__":
    main()
