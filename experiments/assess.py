"""Assess saved paper runs without rerunning simulations or changing results."""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from scipy.stats import t as student_t
from scipy.stats import binomtest
from experiments._runner import _checkpoint_archive, _reference_checks, write_json

ROOT = Path(__file__).parent


def _final_statistics(paper, case, run, row, statistics):
    """Export scalar and vector endpoints without discarding uncertainty."""
    records = []
    for metric, summaries in statistics.items():
        mean = summaries["mean"]
        for component in np.ndindex(mean.shape[1:]):
            endpoint = (-1,) + component
            record = {
                "paper": paper,
                "case": case["id"],
                "policy": row["label"],
                "horizon": run["horizon"],
                "runs": run["runs"],
                "metric": metric,
                "component": str(list(component)) if component else "",
                "mean": float(mean[endpoint]),
            }
            for name in ("std", "se"):
                if name in summaries:
                    record[name] = float(summaries[name][endpoint])
            for i, quantile in enumerate(run["quantile_levels"]):
                if "quantiles" in summaries:
                    record[f"q{int(100*quantile):02d}"] = float(
                        summaries["quantiles"][(i,) + endpoint]
                    )
            if "bootstrap_95_interval" in summaries:
                for i, bound in enumerate(("bootstrap_low", "bootstrap_high")):
                    record[bound] = float(
                        summaries["bootstrap_95_interval"][(i,) + endpoint]
                    )
            records.append(record)
    return records


def _paper_reports(directory, manifests, all_runs, comparisons):
    # Rebuild from every saved case, including separately launched longer runs.
    # A selectively launched runner's summary covers only that invocation.
    for paper, manifest in manifests.items():
        saved = [(case, path, run) for p, case, path, run in all_runs if p == paper]
        output = directory / paper
        output.mkdir(parents=True, exist_ok=True)
        rows = [
            {
                "case": case["id"],
                "horizon": run["horizon"],
                "paper_horizon": case["paper_horizon"],
                "status": "completed" if run["complete"] else "incomplete",
                "policies": run["policies"],
            }
            for case, _, run in saved
        ]
        write_json(output / "summary.json", rows)
        lines = [
            f"# {manifest['title']}: saved results",
            "",
            "[Cross-paper assessment](../REPORT.md) · [Final statistics](../final_statistics.csv)",
            "",
            "These results combine every saved review and matched-horizon run. Completion records execution; the assessment separately evaluates agreement with published results.",
            "",
            "| Case | T | Repetitions | Completed policies | Execution | Curves |",
            "| --- | ---: | ---: | ---: | --- | --- |",
        ]
        for case, path, run in saved:
            relative = path.parent.relative_to(output).as_posix()
            completed = sum(r["status"] == "completed" for r in run["policies"])
            plot = (
                f"[SVG]({relative}/curves.svg)"
                if path.with_name("curves.svg").exists()
                else "—"
            )
            lines.append(
                f"| [{case['id']}]({relative}/metadata.json) | {run['horizon']} | {run['runs']} | {completed}/{len(case['policies'])} | {'complete' if run['complete'] else 'incomplete'} | {plot} |"
            )
        counts = Counter(c["status"] for c in comparisons if c["paper"] == paper)
        lines += [
            "",
            f"Published numeric target checks: {dict(counts)}.",
            "",
            "Curves, final per-run values, uncertainty, seeds and full settings are stored beside each metadata file. Runtime measurements include instrumentation and concurrent execution.",
        ]
        (output / "REPORT.md").write_text("\n".join(lines) + "\n")


def assess(directory):
    directory = Path(directory)
    manifests = {
        p.parent.name: json.loads(p.read_text()) for p in ROOT.glob("*/config.json")
    }
    targets = json.loads((ROOT / "paper_targets.json").read_text())["targets"]
    all_runs, cases, comparisons, paired, failure_rates, diagnostics = (
        [],
        [],
        [],
        [],
        [],
        [],
    )
    final_statistics = []
    parameter_checks, prefix_checks = [], []
    for paper, manifest in manifests.items():
        for case in manifest["cases"]:
            record = {
                "paper": paper,
                "case": case["id"],
                "locator": case["locator"],
                "paper_horizon": case["paper_horizon"],
            }
            if case.get("blocked"):
                cases.append({**record, "status": "blocked", "reason": case["blocked"]})
                continue
            files = sorted(
                (directory / paper / case["id"]).glob("T*/metadata.json"),
                key=lambda path: int(path.parent.name[1:]),
            )
            runs = [json.loads(p.read_text()) for p in files]
            if not runs:
                cases.append({**record, "status": "missing", "reason": "No saved run."})
                continue
            best = max(runs, key=lambda r: r["horizon"])
            record.update(
                horizons=sorted(r["horizon"] for r in runs),
                repetitions=sorted({r["runs"] for r in runs}),
                status=(
                    "executed"
                    if all(r["complete"] for r in runs)
                    else (
                        "execution_failure"
                        if any(
                            p["status"] == "failed" for r in runs for p in r["policies"]
                        )
                        else "incomplete"
                    )
                ),
                final_horizon_matched=any(
                    r["complete"] and r["horizon"] == case["paper_horizon"]
                    for r in runs
                ),
                result=f"{paper}/{case['id']}/T{best['horizon']}/metadata.json",
            )
            if case["problem"].get("kind") == "quantile_condition":
                record["final_horizon_matched"] = None
                record["evaluation"] = "deterministic_quadrature"
            cases.append(record)
            for path, run in zip(files, runs):
                if any(run["case"][key] != case[key] for key in ("problem", "policies")):
                    raise ValueError(f"{path}: saved recipe does not match the manifest")
                all_runs.append((paper, case, path, run))
                if not run["policies"]:
                    continue  # First policy is still running; metadata precedes results.
                archive = _checkpoint_archive(path.parent, run)
                if archive is None:
                    if any(p["status"] == "completed" for p in run["policies"]):
                        raise ValueError(
                            f"{path}: completed policy has no statistics archive"
                        )
                    continue
                # Evaluate only targets actually represented by a stored checkpoint.
                target_case = case.get("diagnostic_for", case["id"])
                applicable = [
                    r
                    for r in targets
                    if r["paper"] == paper and r["case"] == target_case
                ]
                with np.load(archive, allow_pickle=False) as arrays:
                    if (
                        case["problem"].get("kind") == "suffix_storage"
                        and run["complete"]
                    ):
                        estimate = float(arrays["p0::stored_values::mean"][-1])
                        se = float(arrays["p0::stored_values::se"][-1])
                        prediction = float(np.sum(1 / np.arange(1, run["horizon"] + 1)))
                        diagnostics.append(
                            {
                                "paper": paper,
                                "case": case["id"],
                                "horizon": run["horizon"],
                                "metric": "retained_suffix_records",
                                "estimate": estimate,
                                "monte_carlo_se": se,
                                "theoretical_mean": prediction,
                                "status": (
                                    "within_3_se"
                                    if abs(estimate - prediction) <= 3 * se
                                    else "outside_3_se"
                                ),
                            }
                        )
                    for row in run["policies"]:
                        if row["status"] != "completed":
                            continue
                        stats = {}
                        prefix = f"p{row['index']}::"
                        for key in arrays.files:
                            if key.startswith(prefix) and key.count("::") == 2:
                                _, metric, stat = key.split("::")
                                stats.setdefault(metric, {})[stat] = arrays[key]
                        final_statistics.extend(
                            _final_statistics(paper, case, run, row, stats)
                        )
                        checks = _reference_checks(
                            {"references": applicable},
                            row["label"],
                            stats,
                            arrays["steps"],
                        )
                        for check in checks:
                            check.update(
                                run_horizon=run["horizon"], run_repetitions=run["runs"]
                            )
                            if "diagnostic_for" in case:
                                original = next(
                                    c
                                    for c in manifest["cases"]
                                    if c["id"] == target_case
                                )
                                check.update(
                                    diagnostic_case=case["id"],
                                    same_problem_as_paper=case["problem"]
                                    == original["problem"],
                                )
                                parameter_checks.append(check)
                            else:
                                comparisons.append(check)
                        if (
                            paper
                            in {"sda_2020", "cvar_2021", "fast_nonparametric_2023"}
                            and "diagnostic_for" not in case
                            and row["recipe"].get("tuning")
                            not in {"horizon", "nonstationary", "revenue"}
                        ):
                            for reference in applicable:
                                metric = reference.get("metric", "pseudo_regret")
                                if metric != "pseudo_regret":
                                    continue
                                if (
                                    reference["policy"] != row["label"]
                                    or reference["horizon"] <= run["horizon"]
                                ):
                                    continue
                                estimate = float(stats[metric]["mean"][-1])
                                if estimate > reference["mean"]:
                                    prefix_checks.append(
                                        {
                                            **reference,
                                            "run_horizon": run["horizon"],
                                            "estimate": estimate,
                                            "monte_carlo_se": float(
                                                stats[metric]["se"][-1]
                                            ),
                                            "note": "A shorter prefix already exceeds the later printed mean. This is a consistency screen, not a matched-horizon test; it assumes identical inputs and an unchanged anytime policy. Published variance may be unavailable.",
                                        }
                                    )
                    # The unit of paired uncertainty is one independently seeded
                    # problem/trajectory, not individual pulls within a trajectory.
                    completed = [
                        r for r in run["policies"] if r["status"] == "completed"
                    ]
                    if (
                        paper == "gradient_2025"
                        and case["id"] == "two-arm-critical-rate"
                        and run["horizon"] == 20000
                    ):
                        reported = {0.05: 0.0006, 0.1: 0.005, 0.2: 0.036, 0.5: 0.155}
                        for row in completed:
                            eta = row["recipe"]["parameters"]["eta"]
                            values = arrays[
                                f"p{row['index']}::pull_counts::final_values"
                            ]
                            # Exactly equivalent for this two-arm instance, with
                            # no floating accumulation error at the threshold.
                            count = int(np.sum(values[:, 1] > run["horizon"] / 2))
                            interval = binomtest(count, len(values)).proportion_ci(
                                method="wilson"
                            )
                            test = binomtest(count, len(values), p=reported[eta])
                            failure_rates.append(
                                {
                                    "paper": paper,
                                    "case": case["id"],
                                    "policy": row["label"],
                                    "horizon": 20000,
                                    "failures": count,
                                    "runs": len(values),
                                    "estimate": count / len(values),
                                    "published_fraction": reported[eta],
                                    "published_runs": 10000,
                                    "wilson_95_interval": [
                                        float(interval.low),
                                        float(interval.high),
                                    ],
                                    "descriptive_exact_binomial_pvalue": float(
                                        test.pvalue
                                    ),
                                    "note": "Unadjusted comparison treating the printed paper fraction as fixed; rare failure rates need many more than 100 repetitions.",
                                }
                            )
                    if (
                        completed
                        and f"p{completed[0]['index']}::pseudo_regret::final_values"
                        in arrays
                    ):
                        pairs = [(completed[0], row) for row in completed[1:]]
                        by_label = {row["label"]: row for row in completed}
                        if "CVaR-UCB unclipped" in by_label and "CVaR-UCB" in by_label:
                            pairs.append(
                                (by_label["CVaR-UCB unclipped"], by_label["CVaR-UCB"])
                            )
                        for ref, row in pairs:
                            np.testing.assert_array_equal(
                                arrays[f"p{ref['index']}::run_seeds"],
                                arrays[f"p{row['index']}::run_seeds"],
                            )
                            a = arrays[f"p{ref['index']}::pseudo_regret::final_values"]
                            b = arrays[f"p{row['index']}::pseudo_regret::final_values"]
                            delta = b - a
                            se = (
                                delta.std(ddof=1) / np.sqrt(len(delta))
                                if len(delta) > 1
                                else np.nan
                            )
                            radius = (
                                student_t.ppf(0.975, len(delta) - 1) * se
                                if len(delta) > 1
                                else np.nan
                            )
                            paired.append(
                                {
                                    "paper": paper,
                                    "case": case["id"],
                                    "horizon": run["horizon"],
                                    "policy": row["label"],
                                    "reference_policy": ref["label"],
                                    "mean_regret_difference": float(delta.mean()),
                                    "paired_se": float(se),
                                    "pointwise_95_t_interval": [
                                        float(delta.mean() - radius),
                                        float(delta.mean() + radius),
                                    ],
                                    "note": "Descriptive paired mean interval; no multiple-comparison or heavy-tail guarantee.",
                                }
                            )
    # One comparison per table entry: prefer a matched horizon checkpoint over
    # shorter runs, then the longest matching saved trajectory.
    unique = {}
    for row in comparisons:
        key = (
            row["paper"],
            row["case"],
            row["policy"],
            row["horizon"],
            row.get("metric", "pseudo_regret"),
        )
        score = (row["status"] != "not_comparable_horizon", row["run_horizon"])
        if key not in unique or score > unique[key][0]:
            unique[key] = (score, row)
    comparisons = [r for _, r in unique.values()]
    prefix_unique = {}
    for row in prefix_checks:
        key = (
            row["paper"],
            row["case"],
            row["policy"],
            row["horizon"],
            row.get("metric", "pseudo_regret"),
        )
        if key in unique and unique[key][1]["status"] != "not_comparable_horizon":
            continue
        if (
            key not in prefix_unique
            or row["run_horizon"] > prefix_unique[key]["run_horizon"]
        ):
            prefix_unique[key] = row
    prefix_checks = list(prefix_unique.values())
    failures = [
        {
            "paper": p,
            "case": c["id"],
            "horizon": r["horizon"],
            "policy": x["label"],
            "error": x.get("error"),
        }
        for p, c, path, r in all_runs
        for x in r["policies"]
        if x["status"] != "completed"
    ]
    result = {
        "cases": cases,
        "numerical_checks": comparisons,
        "paired_comparisons": paired,
        "failure_rate_checks": failure_rates,
        "diagnostic_checks": diagnostics,
        "parameter_checks": parameter_checks,
        "prefix_consistency_checks": prefix_checks,
        "execution_failures": failures,
        "counts": {
            "case_status": dict(Counter(c["status"] for c in cases)),
            "numerical_status": dict(Counter(c["status"] for c in comparisons)),
            "case_horizon_runs": len(all_runs),
            "policy_batches": sum(len(r["policies"]) for *_, r in all_runs),
            "trajectories": sum(
                r["runs"] * sum(p["status"] == "completed" for p in r["policies"])
                for *_, r in all_runs
                if r["case"]["problem"].get("kind") != "quantile_condition"
            ),
        },
    }
    directory.mkdir(parents=True, exist_ok=True)
    write_json(directory / "assessment.json", result)
    fields = [
        "paper",
        "case",
        "policy",
        "horizon",
        "runs",
        "metric",
        "component",
        "mean",
        "std",
        "se",
        "q01",
        "q05",
        "q10",
        "q25",
        "q50",
        "q75",
        "q90",
        "q95",
        "q99",
        "bootstrap_low",
        "bootstrap_high",
    ]
    with (directory / "final_statistics.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(final_statistics)
    _paper_reports(directory, manifests, all_runs, comparisons)
    with (directory / "numerical_checks.csv").open("w", newline="") as handle:
        fields = [
            "paper",
            "case",
            "policy",
            "locator",
            "horizon",
            "run_horizon",
            "run_repetitions",
            "runs",
            "mean",
            "std",
            "estimate",
            "run_std",
            "monte_carlo_se",
            "combined_se",
            "status",
        ]
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(comparisons)
    repetition_counts = sorted({r["runs"] for *_, r in all_runs})
    lines = [
        "# Paper experiment assessment",
        "",
        f"Saved repetition counts: {repetition_counts}; review experiments are primarily capped at 2,000 pulls. Execution, agreement at a table checkpoint, and confirmation of an asymptotic finding are different conclusions.",
        "",
        "| Paper | Executed cases | Blocked / missing / failed | Longest budget |",
        "| --- | ---: | --- | ---: |",
    ]
    for p in sorted(manifests):
        rows = [r for r in cases if r["paper"] == p]
        counts = Counter(r["status"] for r in rows)
        longest = max((max(r.get("horizons", [0])) for r in rows), default=0)
        lines.append(
            f"| {p} | {counts['executed']} | {dict((k,v) for k,v in counts.items() if k!='executed')} | {longest:,} |"
        )
    lines += [
        "",
        "## Numerical agreement",
        "",
        f"Table checks: {dict(Counter(c['status'] for c in comparisons))}.",
        "",
        "Matched checks use a descriptive three-combined-SE tolerance plus printed rounding. This is not an equivalence test or a multiple-comparison guarantee. Missing published variance is not treated as zero. See [all checks](numerical_checks.csv) and [machine-readable assessment](assessment.json).",
        "",
    ]
    flagged = [c for c in comparisons if c["status"] == "outside_3_combined_se"]
    if flagged:
        lines += [
            "| Case / policy | Paper target | Estimate ± MC SE |",
            "| --- | ---: | ---: |",
        ]
        for c in flagged:
            lines.append(
                f"| {c['paper']}/{c['case']} / {c['policy']} at {c['horizon']} | {c['mean']} | {c['estimate']:.3g} ± {c['monte_carlo_se']:.3g} |"
            )
    else:
        lines.append(
            "No matched table entry exceeds the descriptive tolerance among the entries with published uncertainty."
        )
    if prefix_checks or parameter_checks:
        lines += [
            "",
            "## Input and solver consistency checks",
            "",
            "A shortened curve can still expose a discrepancy if it already exceeds a later printed cumulative regret. This screen assumes unchanged inputs and policy tuning; it is not a matched-horizon test.",
            "",
            "| Case / policy | Review T / mean ± SE | Later paper T / mean |",
            "| --- | --- | --- |",
        ]
        for r in prefix_checks:
            lines.append(
                f"| {r['paper']}/{r['case']} / {r['policy']} | {r['run_horizon']} / {r['estimate']:.3f} ± {r['monte_carlo_se']:.3f} | {r['horizon']} / {r['mean']} |"
            )
        lines += [
            "",
            "Dedicated full-horizon parameter diagnostics:",
            "",
            "| Diagnostic | Same problem as paper prose | Paper target | Estimate ± SE | Descriptive comparison |",
            "| --- | --- | ---: | --- | --- |",
        ]
        for r in parameter_checks:
            lines.append(
                f"| {r['diagnostic_case']} | {r['same_problem_as_paper']} | {r['mean']} | {r.get('estimate',float('nan')):.3f} ± {r.get('monte_carlo_se',float('nan')):.3f} | {r['status']} |"
            )
        lines += [
            "",
            "The differing-input diagnostic cannot establish agreement with the prose's experiment. See [findings](FINDINGS.md) for the parameter discrepancy and the [deterministic confidence-solver counterexample](fast_nonparametric_2023/diagnostics/confidence-inversion.json).",
        ]
    if diagnostics:
        lines += [
            "",
            "Finite-horizon suffix-storage checks against the exact harmonic-number expectation:",
            "",
            "| Case | T | Mean ± SE | Exact expectation | Descriptive check |",
            "| --- | ---: | --- | ---: | --- |",
        ]
        for r in diagnostics:
            lines.append(
                f"| {r['case']} | {r['horizon']} | {r['estimate']:.3f} ± {r['monte_carlo_se']:.3f} | {r['theoretical_mean']:.3f} | {r['status']} |"
            )
    if failure_rates:
        lines += [
            "",
            "SGB Figure 1 failure rates at the matched 20,000 horizon:",
            "",
            "| Learning rate | Paper failure fraction | Review fraction | Wilson 95% interval |",
            "| --- | ---: | ---: | --- |",
        ]
        for r in failure_rates:
            low, high = r["wilson_95_interval"]
            lines.append(
                f"| {r['policy']} | {r['published_fraction']:.2%} | {r['estimate']:.1%} | {low:.1%}–{high:.1%} |"
            )
    lines += [
        "",
        "## Results that remain unverified",
        "",
        "- The crop suites use distinct original and transformed empirical samples. All seven original means and all 21 published CVaRs were checked against the rounded paper values; input substitution is not needed.",
        "- Every reduced final horizon below remains unverified against the final paper display. Early regret rankings do not establish logarithmic or polynomial asymptotics. This particularly affects SGB failure exponents, Extreme tail dominance, and robustness claims.",
        "- Published runtime values cannot be reproduced across different hardware, Python implementations and concurrent instrumentation. Relative times are saved as observations, without a hardware-independent performance claim.",
        "- Figures without numerical tables support qualitative comparison only; the rendered paper curves have not been treated as exact numerical observations. Paired review-budget regret differences and uncertainty are recorded in assessment.json.",
        "- With 100 trajectories, heavy-tail means, 1%/99% quantiles and rare SGB failures may be dominated by a few runs. Standard-error and bootstrap summaries are descriptive in these regimes.",
        "- Fast-paper source differences include highest-mean leader ties, exact KL root inversion, and FIMED lower tangents retained across leadership changes. These can shift finite-time rankings relative to the supplement; they are documented in the suite inventory.",
        "",
        "## Execution failures",
        "",
        json.dumps(failures, indent=2) if failures else "None.",
        "",
        "## Exhaustive case coverage",
        "",
        "A short budget is an inconclusive reproduction, not evidence that the paper result is false.",
        "",
        "| Paper / case | Status | Saved horizons | Final paper horizon matched |",
        "| --- | --- | --- | --- |",
    ]
    for c in cases:
        label = f"{c['paper']}/{c['case']}"
        if "result" in c:
            label = f"[{label}]({c['result']})"
        lines.append(
            f"| {label} | {c['status']} | {c.get('horizons','—')} | {c.get('final_horizon_matched','—')} |"
        )
    (directory / "REPORT.md").write_text("\n".join(lines) + "\n")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, nargs="?", default=ROOT / "results")
    result = assess(parser.parse_args().directory)
    print(json.dumps(result["counts"], indent=2))
