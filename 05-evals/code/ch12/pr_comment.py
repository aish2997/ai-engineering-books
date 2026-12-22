"""Turn a baseline run and a candidate run into a Markdown comment for a pull request."""

from __future__ import annotations

from evalkit import RunResult, compare

MAX_LISTED = 8


def _case_rows(run: RunResult, baseline: RunResult, ids: list[str], scorer: str) -> list[str]:
    by_id = {r.case.id: r for r in run.results}
    before = {r.case.id: r for r in baseline.results}
    rows = ["| Case | Question | Before | Now |", "|---|---|---|---|"]
    for case_id in ids[:MAX_LISTED]:
        r = by_id[case_id]
        rows.append(f"| `{case_id}` | {r.case.input} | {before[case_id].output} | {r.output} |")
    if len(ids) > MAX_LISTED:
        rows.append(f"| | ...and {len(ids) - MAX_LISTED} more in the attached report | | |")
    return rows


def render_comment(baseline: RunResult, candidate: RunResult, checks: list, meta: dict, baseline_meta: dict, passed: bool) -> str:
    diff = compare(baseline, candidate)
    regressed, fixed = diff["correct"]["regressed"], diff["correct"]["fixed"]
    lines = [
        f"## Eval gate: {'passed' if passed else 'FAILED'}",
        "",
        f"Suite `{meta['suite']}` ({meta['cases']} cases), prompt `{meta['prompt']}` (`{meta['prompt_sha']}`) "
        f"compared with baseline prompt `{baseline_meta['prompt']}` (`{baseline_meta['prompt_sha']}`), model `{meta['model']}`.",
        "",
        f"**{len(regressed)} regressed, {len(fixed)} fixed** on `correct`.",
        "",
        "| Slice | Baseline | This PR | Change | Gate |",
        "|---|---|---|---|---|",
    ]
    for c in checks:
        lines.append(f"| {c.name} | {c.baseline:.2f} | {c.candidate:.2f} | {c.delta:+.2f} | {'ok' if c.passed else 'FAIL: ' + c.why} |")
    if regressed:
        lines += ["", f"### Regressed ({len(regressed)})", "", *_case_rows(candidate, baseline, regressed, "correct")]
    if fixed:
        lines += ["", f"### Fixed ({len(fixed)})", "", *_case_rows(candidate, baseline, fixed, "correct")]
    other = [s for s in diff if s != "correct"]
    if other:
        lines += ["", "### Other scores (not gated)", ""]
        lines += [f"- `{s}`: {diff[s]['baseline']:.2f} -> {diff[s]['candidate']:.2f}" for s in other]
    lines += ["", f"<sub>{meta['model_calls']} model calls, {meta['cache_hits']} served from cache.</sub>", ""]
    return "\n".join(lines)
