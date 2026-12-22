"""The chapter's calculations again, with SciPy and NumPy.

Needs `pip install -r ch15/requirements.txt`. Run with `python -m ch15.scipy_check`.
"""

import numpy as np
from scipy import stats as st

from .kvartal import PROMPT_V1, PROMPT_V2, load, run_prompt
from .stats import (flip_counts, flip_test, normal_ci, paired_bootstrap, paired_scores, sample_size_unpaired,
                    wilson_ci)

if __name__ == "__main__":
    cases, _ = load()
    old, new = run_prompt("prompt v1", PROMPT_V1, cases), run_prompt("prompt v2", PROMPT_V2, cases)
    pairs = paired_scores(old, new, "correct")
    a = np.array([p[0] for p in pairs])
    b = np.array([p[1] for p in pairs])
    n, passes = len(a), int(a.sum())

    print("1. Interval for one pass rate (123/150)")
    ours = wilson_ci(passes, n)
    theirs = st.binomtest(passes, n).proportion_ci(confidence_level=0.95, method="wilson")
    exact = st.binomtest(passes, n).proportion_ci(confidence_level=0.95, method="exact")
    print(f"   Wilson, ours:  {ours[0]:.4f} to {ours[1]:.4f}")
    print(f"   Wilson, SciPy: {theirs.low:.4f} to {theirs.high:.4f}")
    print(f"   exact (Clopper-Pearson), SciPy: {exact.low:.4f} to {exact.high:.4f}")
    se = st.sem(a, ddof=0)
    z = st.norm.ppf(0.975)
    print(f"   normal, ours:  {normal_ci(passes, n)[0]:.4f} to {normal_ci(passes, n)[1]:.4f}")
    print(f"   normal, SciPy: {a.mean() - z * se:.4f} to {a.mean() + z * se:.4f}")

    print("\n2. Paired bootstrap of the difference")
    diff, lo, hi = paired_bootstrap(pairs)
    print(f"   ours:  {diff:+.4f}, 95% CI {lo:+.4f} to {hi:+.4f}")
    res = st.bootstrap((b, a), lambda x, y, axis: np.mean(x - y, axis=axis), paired=True, vectorized=True,
                       n_resamples=10_000, confidence_level=0.95, method="percentile",
                       rng=np.random.default_rng(15))
    print(f"   SciPy: {np.mean(b - a):+.4f}, 95% CI {res.confidence_interval.low:+.4f} to "
          f"{res.confidence_interval.high:+.4f}   (standard error {res.standard_error:.4f})")

    print("\n3. Sign test on the flipped cases")
    fixed, regressed = flip_counts(pairs)
    print(f"   ours:  p = {flip_test(fixed, regressed):.4f}")
    print(f"   SciPy: p = {st.binomtest(fixed, fixed + regressed, p=0.5).pvalue:.4f}")

    print("\n4. Unpaired test of 123/150 against 128/150")
    table = np.array([[passes, n - passes], [int(b.sum()), n - int(b.sum())]])
    print(f"   SciPy chi-square test, no continuity correction: p = {st.chi2_contingency(table, correction=False).pvalue:.4f}")
    print(f"   SciPy Fisher exact test: p = {st.fisher_exact(table).pvalue:.4f}")

    print("\n5. Sample size for 80% against 83%, unpaired")
    za, zb = st.norm.ppf(0.975), st.norm.ppf(0.80)
    print(f"   ours:  {sample_size_unpaired(0.80, 0.83):,}")
    print(f"   SciPy quantiles: {int(np.ceil((za + zb) ** 2 * (0.8 * 0.2 + 0.83 * 0.17) / 0.03 ** 2)):,}")
