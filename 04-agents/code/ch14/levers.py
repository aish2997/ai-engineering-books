"""Apply the levers one at a time and measure each on the same 40 tickets.

Run from the code/ folder:  python -m ch14.levers
"""

from .harness import HEADER, LADDER, REJECTED, ROUTED_V1, row, run_mix, summarise


def main() -> None:
    print(HEADER)
    for cfg in LADDER:
        print(row(summarise(cfg, run_mix(cfg))))
    print("\nexperiments that were measured and rejected")
    print(HEADER)
    for cfg in REJECTED:
        print(row(summarise(cfg, run_mix(cfg))))

    print("\ntickets router v1 got wrong")
    for r in run_mix(ROUTED_V1):
        if not r.resolved:
            print(f"  {r.ticket.id:<15} routed to {r.model:<17} {r.run.tool_names()}  final: {r.run.final}")


if __name__ == "__main__":
    main()
