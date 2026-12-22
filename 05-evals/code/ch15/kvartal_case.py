"""The Kvartal case: is 85% really better than 82%?

Run with `python -m ch15.kvartal_case`.
"""

from collections import Counter

from evalkit import compare

from .kvartal import PROMPT_V1, PROMPT_V2, PROMPT_V3, load, run_prompt
from .stats import (detectable_difference, flip_counts, flip_test, paired_bootstrap, paired_scores,
                    report_comparison, sample_size_paired, sample_size_unpaired, unpaired_diff_ci, wilson_ci)

if __name__ == "__main__":
    cases, extra_guidance = load()
    old = run_prompt("prompt v1", PROMPT_V1, cases)
    new = run_prompt("prompt v2", PROMPT_V2, cases)
    n = len(cases)
    pass_old, pass_new = n - len(old.failures("correct")), n - len(new.failures("correct"))

    print("1. The headline")
    for run, passes in ((old, pass_old), (new, pass_new)):
        lo, hi = wilson_ci(passes, n)
        print(f"   {run.name}: {passes}/{n} = {passes / n:.1%}   95% CI {lo:.1%} to {hi:.1%}")

    diff, lo, hi = unpaired_diff_ci(pass_old, n, pass_new, n)
    print("\n2. Treating the two runs as independent samples (unpaired)")
    print(f"   difference {diff * 100:+.1f} points, 95% CI {lo * 100:+.1f} to {hi * 100:+.1f}")

    pairs = paired_scores(old, new, "correct")
    fixed, regressed = flip_counts(pairs)
    diff, lo, hi = paired_bootstrap(pairs)
    print("\n3. Using the fact that both ran on the same cases (paired)")
    print(f"   same result on {n - fixed - regressed} cases; {fixed} fixed, {regressed} regressed")
    print(f"   difference {diff * 100:+.1f} points, 95% CI {lo * 100:+.1f} to {hi * 100:+.1f}")
    print(f"   sign test on {fixed} vs {regressed}: p = {flip_test(fixed, regressed):.2f}")

    flip_rate = (fixed + regressed) / n
    print("\n4. Could 150 cases have settled it?")
    print(f"   flip rate {flip_rate:.1%}; smallest difference 150 paired cases detect 80% of the time: "
          f"{detectable_difference(n, flip_rate) * 100:.1f} points")
    print(f"   cases needed to detect 3 points: {sample_size_paired(0.03, flip_rate)} paired, "
          f"{sample_size_unpaired(0.82, 0.85)} per system unpaired")

    by_id = {r.case.id: r for r in new.results}
    report = compare(old, new)["correct"]
    print("\n5. Where the flips are")
    print(f"   fixed:     {dict(Counter(by_id[i].case.tags[0] for i in report['fixed']))}")
    print(f"   regressed: {dict(Counter(by_id[i].case.tags[0] for i in report['regressed']))}")
    guidance = [c for c in cases if "guidance" in c.tags]
    lo, hi = wilson_ci(len(guidance) - len(report["regressed"]), len(guidance))
    print(f"   guidance slice under v2: {len(guidance) - len(report['regressed'])}/{len(guidance)}, 95% CI {lo:.0%} to {hi:.0%}")

    print("\n6. Re-test on a larger guidance slice (20 original + 100 new cases)")
    grown = guidance + extra_guidance
    print("   " + report_comparison(run_prompt("prompt v1", PROMPT_V1, grown), run_prompt("prompt v2", PROMPT_V2, grown),
                                    "correct").replace("\n", "\n   "))

    print("\n7. Prompt v3 (keeps the fix, adds a rule for guidance questions), all 250 cases")
    everything = cases + extra_guidance
    print("   " + report_comparison(run_prompt("prompt v1", PROMPT_V1, everything),
                                    run_prompt("prompt v3", PROMPT_V3, everything), "correct").replace("\n", "\n   "))
