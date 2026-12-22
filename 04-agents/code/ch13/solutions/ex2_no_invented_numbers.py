"""Exercise 2: reject a draft that contains a number the agent never recorded.

Every number in the summary must be a recorded figure, a value the tools
computed (growth, margin), part of the period label, or a number that
appears in the filing itself.

Run from the code/ folder:  python -m ch13.solutions.ex2_no_invented_numbers
"""

import re

from ..filing_agent import FilingJob, fmt
from ..run_events import load_events
from ..worker import handle

NUMBER = re.compile(r"\d[\d,]*\.?\d*")


def invented_numbers(summary: str, job: FilingJob) -> list[str]:
    allowed = {fmt(abs(f["value"])) for f in job.figures.values()}
    rev = job.figures["revenue"]["value"]
    allowed |= {f"{rev / job.prior_revenue - 1:+.1%}".strip("+-%"), f"{job.figures['gross_profit']['value'] / rev:.1%}".strip("%")}
    in_filing = set(NUMBER.findall(job.text))
    return [n for n in NUMBER.findall(summary) if n.rstrip(".") not in allowed and n.rstrip(".") not in in_filing]


def main() -> None:
    event = load_events()[0]
    message = handle(event)
    job = FilingJob(event)
    job.figures = message["figures"]
    print(f"agent's draft:   invented numbers {invented_numbers(message['text'], job)}")
    padded = message["text"] + " Management expects margins to reach 45.0% next year."
    print(f"tampered draft:  invented numbers {invented_numbers(padded, job)}")


if __name__ == "__main__":
    main()
