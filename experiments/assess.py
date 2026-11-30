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
from experiments._runner import _reference_checks, write_json

ROOT = Path(__file__).parent


def assess(directory):
    directory = Path(directory)
    manifests = {p.parent.name: json.loads(p.read_text()) for p in ROOT.glob("*/config.json")}
    targets = json.loads((ROOT / "paper_targets.json").read_text())["targets"]
    all_runs, cases, comparisons, paired, failure_rates = [], [], [], [], []
    for paper, manifest in manifests.items():
        for case in manifest["cases"]:
            record = {"paper": paper, "case": case["id"], "locator": case["locator"],
                      "paper_horizon": case["paper_horizon"]}
            if case.get("blocked"):
                cases.append({**record, "status": "blocked", "reason": case["blocked"]})
                continue
            files = sorted((directory / paper / case["id"]).glob("T*/metadata.json"))
            runs = [json.loads(p.read_text()) for p in files]
            if not runs:
                cases.append({**record,"status":"missing","reason":"No saved run."})
                continue
            best = max(runs,key=lambda r:r["horizon"])
            record.update(horizons=sorted(r["horizon"] for r in runs),
                          repetitions=sorted({r["runs"] for r in runs}),
                          status="executed" if all(r["complete"] for r in runs) else "execution_failure",
                          final_horizon_matched=best["horizon"]==case["paper_horizon"],
                          result=f"{paper}/{case['id']}/T{best['horizon']}/metadata.json")
            cases.append(record)
            for path,run in zip(files,runs):
                all_runs.append((paper,case,path,run))
                # Evaluate only targets actually represented by a stored checkpoint.
                applicable = [r for r in targets if r["paper"]==paper and r["case"]==case["id"]]
                with np.load(path.with_name("statistics.npz"),allow_pickle=False) as arrays:
                    for row in run["policies"]:
                        if row["status"]!="completed":continue
                        stats = {}
                        prefix = f"p{row['index']}::"
                        for key in arrays.files:
                            if key.startswith(prefix) and key.count("::")==2:
                                _,metric,stat = key.split("::")
                                stats.setdefault(metric,{})[stat]=arrays[key]
                        checks = _reference_checks({"references":applicable},row["label"],stats,arrays["steps"])
                        for check in checks:
                            check.update(run_horizon=run["horizon"],run_repetitions=run["runs"])
                            comparisons.append(check)
                    # The unit of paired uncertainty is one independently seeded
                    # problem/trajectory, not individual pulls within a trajectory.
                    completed = [r for r in run["policies"] if r["status"]=="completed"]
                    if paper=="gradient_2025" and case["id"]=="two-arm-critical-rate" and run["horizon"]==20000:
                        reported={.05:.0006,.1:.005,.2:.036,.5:.155}
                        for row in completed:
                            eta=row["recipe"]["parameters"]["eta"]
                            values=arrays[f"p{row['index']}::pseudo_regret::final_values"]
                            count=int(np.sum(values>run["horizon"]*.1/2))
                            interval=binomtest(count,len(values)).proportion_ci(method="wilson")
                            test=binomtest(count,len(values),p=reported[eta])
                            failure_rates.append({"paper":paper,"case":case["id"],"policy":row["label"],
                                "horizon":20000,"failures":count,"runs":len(values),"estimate":count/len(values),
                                "published_fraction":reported[eta],"published_runs":10000,
                                "wilson_95_interval":[float(interval.low),float(interval.high)],
                                "descriptive_exact_binomial_pvalue":float(test.pvalue),
                                "note":"Unadjusted comparison treating the printed paper fraction as fixed; rare failure rates need many more than 100 repetitions."})
                    if completed and f"p{completed[0]['index']}::pseudo_regret::final_values" in arrays:
                        ref = completed[0]
                        a = arrays[f"p{ref['index']}::pseudo_regret::final_values"]
                        for row in completed[1:]:
                            b = arrays[f"p{row['index']}::pseudo_regret::final_values"]
                            delta = b-a
                            se = delta.std(ddof=1)/np.sqrt(len(delta)) if len(delta)>1 else np.nan
                            radius = student_t.ppf(.975,len(delta)-1)*se if len(delta)>1 else np.nan
                            paired.append({"paper":paper,"case":case["id"],"horizon":run["horizon"],
                                "policy":row["label"],"reference_policy":ref["label"],
                                "mean_regret_difference":float(delta.mean()),"paired_se":float(se),
                                "pointwise_95_t_interval":[float(delta.mean()-radius),float(delta.mean()+radius)],
                                "note":"Descriptive paired mean interval; no multiple-comparison or heavy-tail guarantee."})
    # One comparison per table entry: prefer a matched horizon checkpoint over
    # shorter runs, then the longest matching saved trajectory.
    unique = {}
    for row in comparisons:
        key = (row["paper"],row["case"],row["policy"],row["horizon"],row.get("metric","pseudo_regret"))
        score = (row["status"]!="not_comparable_horizon",row["run_horizon"])
        if key not in unique or score>unique[key][0]:unique[key]=(score,row)
    comparisons = [r for _,r in unique.values()]
    failures = [{"paper":p,"case":c["id"],"horizon":r["horizon"],"policy":x["label"],"error":x.get("error")}
                for p,c,path,r in all_runs for x in r["policies"] if x["status"]!="completed"]
    result = {"cases":cases,"numerical_checks":comparisons,"paired_comparisons":paired,
              "failure_rate_checks":failure_rates,
              "execution_failures":failures,"counts":{
                  "case_status":dict(Counter(c["status"] for c in cases)),
                  "numerical_status":dict(Counter(c["status"] for c in comparisons)),
                  "case_horizon_runs":len(all_runs),
                  "policy_batches":sum(len(r["policies"]) for *_,r in all_runs),
                  "trajectories":sum(r["runs"]*sum(p["status"]=="completed" for p in r["policies"]) for *_,r in all_runs)}}
    directory.mkdir(parents=True,exist_ok=True)
    write_json(directory/"assessment.json",result)
    with (directory/"numerical_checks.csv").open("w",newline="") as handle:
        fields=["paper","case","policy","locator","horizon","run_horizon","mean","estimate","monte_carlo_se","combined_se","status"]
        writer=csv.DictWriter(handle,fieldnames=fields,extrasaction="ignore")
        writer.writeheader();writer.writerows(comparisons)
    repetition_counts=sorted({r["runs"] for *_,r in all_runs})
    lines=["# Paper experiment assessment","",
           f"Saved repetition counts: {repetition_counts}; review experiments are primarily capped at 2,000 pulls. Execution, agreement at a table checkpoint, and confirmation of an asymptotic finding are different conclusions.","",
           "| Paper | Executed cases | Blocked / missing / failed | Longest budget |","| --- | ---: | --- | ---: |"]
    for p in sorted(manifests):
        rows=[r for r in cases if r["paper"]==p]
        counts=Counter(r["status"] for r in rows)
        longest=max((max(r.get("horizons",[0])) for r in rows),default=0)
        lines.append(f"| {p} | {counts['executed']} | {dict((k,v) for k,v in counts.items() if k!='executed')} | {longest:,} |")
    lines += ["","## Numerical agreement","",
        f"Table checks: {dict(Counter(c['status'] for c in comparisons))}.","",
        "Matched checks use a descriptive three-combined-SE tolerance plus printed rounding. This is not an equivalence test or a multiple-comparison guarantee. Missing published variance is not treated as zero. See [all checks](numerical_checks.csv) and [machine-readable assessment](assessment.json).",""]
    flagged=[c for c in comparisons if c["status"]=="outside_3_combined_se"]
    if flagged:
        lines += ["| Case / policy | Paper target | Estimate ± MC SE |","| --- | ---: | ---: |"]
        for c in flagged:
            lines.append(f"| {c['paper']}/{c['case']} / {c['policy']} at {c['horizon']} | {c['mean']} | {c['estimate']:.3g} ± {c['monte_carlo_se']:.3g} |")
    else:lines.append("No matched table entry exceeds the descriptive tolerance among the entries with published uncertainty.")
    if failure_rates:
        lines += ["","SGB Figure 1 failure rates at the matched 20,000 horizon:","",
                  "| Learning rate | Paper failure fraction | Review fraction | Wilson 95% interval |","| --- | ---: | ---: | --- |"]
        for r in failure_rates:
            low,high=r["wilson_95_interval"]
            lines.append(f"| {r['policy']} | {r['published_fraction']:.2%} | {r['estimate']:.1%} | {low:.1%}–{high:.1%} |")
    lines += ["","## Results that remain unverified","",
        "- The nine CVaR crop cases need the exact original reward dataset. The available crop sample has different reported means; substituting it would change the experiment.",
        "- Every reduced final horizon below remains unverified against the final paper display. Early regret rankings do not establish logarithmic or polynomial asymptotics. This particularly affects SGB failure exponents, Extreme tail dominance, and robustness claims.",
        "- Published runtime values cannot be reproduced across different hardware, Python implementations and concurrent instrumentation. Relative times are saved as observations, without a hardware-independent performance claim.",
        "- Figures without numerical tables support qualitative comparison only; the rendered paper curves have not been treated as exact numerical observations. Paired review-budget regret differences and uncertainty are recorded in assessment.json.",
        "- With 100 trajectories, heavy-tail means, 1%/99% quantiles and rare SGB failures may be dominated by a few runs. Standard-error and bootstrap summaries are descriptive in these regimes.",
        "- Fast-paper source differences include highest-mean leader ties, exact KL root inversion, and FIMED lower tangents retained across leadership changes. These can shift finite-time rankings relative to the supplement; they are documented in the suite inventory.","",
        "## Execution failures","",json.dumps(failures,indent=2) if failures else "None.","",
        "## Exhaustive case coverage","",
        "A short budget is an inconclusive reproduction, not evidence that the paper result is false.","",
        "| Paper / case | Status | Saved horizons | Final paper horizon matched |","| --- | --- | --- | --- |"]
    for c in cases:
        label=f"{c['paper']}/{c['case']}"
        if "result" in c:label=f"[{label}]({c['result']})"
        lines.append(f"| {label} | {c['status']} | {c.get('horizons','—')} | {c.get('final_horizon_matched','—')} |")
    (directory/"REPORT.md").write_text("\n".join(lines)+"\n")
    return result


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory",type=Path,nargs="?",default=ROOT/"results")
    result=assess(parser.parse_args().directory)
    print(json.dumps(result["counts"],indent=2))
