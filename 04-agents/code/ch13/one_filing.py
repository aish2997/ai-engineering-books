"""One filing, step by step, to see the agent recover from a units mistake.

Run from the code/ folder:  python -m ch13.one_filing
"""

from agentkit import print_run, run_agent

from .filing_agent import SYSTEM_PROMPT, FilingJob, analyst_model
from .run_events import load_events
from .worker import MAX_STEPS


def main() -> None:
    event = load_events()[1]  # Brightwater Foods, reported in thousands
    job = FilingJob(event)
    run = run_agent(analyst_model(), job.tools(), f"Summarise filing {event['filing_id']} ({event['company']}).",
                    system=SYSTEM_PROMPT, max_steps=MAX_STEPS)
    print_run(run, width=118)


if __name__ == "__main__":
    main()
