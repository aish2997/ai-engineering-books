"""Fault drills: five failures one at a time, then a replayed outage."""

from __future__ import annotations

from .lexa import build
from .reliability import RetryPolicy, Unavailable
from .simulated import AuthError, InvalidRequest, Overloaded, RateLimited


def replay_outage(policy: RetryPolicy = RetryPolicy(), outage: tuple[float, float] = (100.0, 400.0)) -> list[tuple[float, str, float]]:
    """Thirty questions, one every 20 seconds, while the primary hangs during `outage`.

    Returns (arrival time, who answered, seconds the user waited) per question.
    """
    lexa, primary, _ = build(policy)
    primary.outage = outage
    questions = ["How long is the initial term?", "Which law governs the agreement?", "Can the price go up?"]
    served = []
    for i in range(30):
        arrival = i * 20.0
        lexa.clock.t = arrival  # each request has its own timeline; they overlap in real life
        try:
            answer = lexa.ask("msa-harbourline", questions[i % 3])
            served.append((arrival, answer.model, answer.seconds))
        except Unavailable:
            served.append((arrival, "nobody", lexa.clock.now() - arrival))
    return served


def summarise(served: list[tuple[float, str, float]], outage: tuple[float, float] = (100.0, 400.0)) -> None:
    for label, rows in [("before and after", [r for r in served if not outage[0] <= r[0] < outage[1]]),
                        ("during the outage", [r for r in served if outage[0] <= r[0] < outage[1]])]:
        waits = sorted(r[2] for r in rows)
        by = {name: sum(1 for r in rows if r[1] == name) for name in sorted({r[1] for r in rows})}
        slow = sum(1 for w in waits if w > 10)
        print(f"  {label:<18}{len(rows):>3} questions  answered by {by}  "
              f"median wait {waits[len(waits) // 2]:.1f}s, longest {waits[-1]:.1f}s, over 10s: {slow}")


if __name__ == "__main__":
    scenarios = [
        ("a rate limit that says when to come back", [RateLimited(retry_after=2.0)], []),
        ("the primary overloaded three times", [Overloaded(), Overloaded(), Overloaded()], []),
        ("a bad API key on the primary", [AuthError("invalid key")], []),
        ("a malformed request", [InvalidRequest("max_tokens must be positive")], []),
        ("both models down", [Overloaded()] * 3, [Overloaded()] * 3),
    ]
    for title, primary_faults, fallback_faults in scenarios:
        lexa, primary, fallback = build()
        primary.fail_next, fallback.fail_next = list(primary_faults), list(fallback_faults)
        print(title)
        try:
            answer = lexa.ask("msa-harbourline", "How long is the initial term?")
            outcome = f"{answer.status} by {answer.model} in {answer.seconds}s, degraded={answer.degraded}"
        except (Unavailable, InvalidRequest) as err:
            outcome = f"{type(err).__name__}: {err}"
        for line in lexa.model.log:
            print(f"  {line}")
        print(f"  -> {outcome}\n")

    print("Replay: the primary hangs from t=100s to t=400s")
    summarise(replay_outage())
