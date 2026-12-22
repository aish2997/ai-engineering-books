"""Exercise 2: repeated trials for a non-deterministic model.

A wrapper makes the scripted model flaky: with a fixed seed, about one answer
in six comes back hedged and without the fact. Each case is run five times
and passes if at least four trials pass.

Run from the code/ folder:  python -m ch12.solutions.ex2_trials
"""

import random

from common import Reply

from ch12.helpline import load_prompt, model
from ch12.suite import correct, load_suite

TRIALS = 5
REQUIRED = 4


class FlakyModel:
    def __init__(self, inner, seed: int, rate: float = 0.17) -> None:
        self.inner, self.rng, self.rate = inner, random.Random(seed), rate

    def complete(self, prompt: str, system: str = "", max_tokens: int = 16000) -> Reply:
        if self.rng.random() < self.rate:
            return Reply(text="It depends on the product. Please check your order confirmation.")
        return self.inner.complete(prompt, system=system, max_tokens=max_tokens)


def main() -> None:
    flaky = FlakyModel(model, seed=3)
    system = load_prompt("v2")
    cases = [c for c in load_suite("smoke") if "warranty" in c.tags]
    single_trial_passes = 0
    verdicts = {"stable pass": 0, "stable fail": 0, "flaky": 0}
    gated_passes = 0
    for case in cases:
        passes = [correct(case, flaky.complete(case.input, system=system).text).passed for _ in range(TRIALS)]
        single_trial_passes += passes[0]
        kind = "stable pass" if all(passes) else "stable fail" if not any(passes) else "flaky"
        verdicts[kind] += 1
        gated_passes += sum(passes) >= REQUIRED
        print(f"{case.id:<26}{''.join('P' if p else '.' for p in passes)}  {sum(passes)}/{TRIALS}  {kind}")
    print(f"\nfirst trial only: {single_trial_passes}/{len(cases)} pass")
    print(f"{REQUIRED}-of-{TRIALS} rule:     {gated_passes}/{len(cases)} pass   {verdicts}")


if __name__ == "__main__":
    main()
