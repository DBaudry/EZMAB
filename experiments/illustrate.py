"""Regenerate distribution illustrations and endpoint diagnostics from saved data."""

import argparse
import json
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from scipy.stats import norm

import ezmab
from ezmab.plotting import paper_style
from experiments._models import make_environment, clipped_mixture_cvar, CachedDiscrete


def _pdf(arm, x):
    if isinstance(arm, ezmab.Gaussian):
        return norm.pdf(x, arm.mean, arm.std)
    if isinstance(arm, ezmab.ClippedGaussian):
        return norm.pdf(x, arm.loc, arm.scale) * ((x > arm.lower) & (x < arm.upper))
    if isinstance(arm, ezmab.Mixture):
        return sum(w * _pdf(c, x) for c, w in zip(arm.components, arm.weights))
    return arm._distribution.pdf(x)


def distribution_figures(output):
    import matplotlib.pyplot as plt

    output = Path(output)
    for path in sorted(Path(__file__).parent.glob("*/config.json")):
        paper = json.loads(path.read_text())
        for case in paper["cases"]:
            problem = case["problem"]
            name = case["id"]
            relevant = (
                paper["id"] == "randomized_2023"
                and (
                    name.startswith("beta-")
                    and "runtime" not in name
                    or name.startswith("h-npts-mixture")
                )
                or paper["id"] == "dirichlet_2021"
                and name in ("gaussian-mixture", "dssat-support-bounds")
                or paper["id"] == "fast_nonparametric_2023"
                and name in ("beta-5", "beta-50")
                or paper["id"] == "cvar_2021"
                and name
                in (
                    "multinomial-1-alpha-0.1",
                    "clipped-mixture-4-alpha-0.1",
                    "dssat-main-four-alpha-0.2",
                    "dssat-appendix-seven-alpha-0.2",
                    "dssat-conservative-four-alpha-0.2",
                )
            )
            if not relevant:
                continue
            from experiments.crops import prepare_case

            env = make_environment(
                prepare_case(case)["problem"],
                case["paper_horizon"],
                np.random.default_rng(42),
            )
            arms = env.arms
            folder = output / paper["id"] / "illustrations"
            folder.mkdir(parents=True, exist_ok=True)
            with paper_style():
                fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
                for i, arm in enumerate(arms):
                    if isinstance(arm, CachedDiscrete):
                        y, edges = np.histogram(
                            arm.values,
                            bins=100,
                            weights=arm.probabilities,
                            density=True,
                        )
                        ax.stairs(y, edges, label=f"Arm {i+1}")
                        ax.set_ylabel("Density (binned empirical law)")
                    elif isinstance(arm, ezmab.FiniteSupport):
                        if len(arm.values) > 100:
                            y, edges = np.histogram(
                                arm.values,
                                bins=100,
                                weights=arm.probabilities,
                                density=True,
                            )
                            ax.stairs(y, edges, label=f"Arm {i+1}")
                            ax.set_ylabel("Density (binned empirical law)")
                        else:
                            ax.plot(
                                arm.values,
                                arm.probabilities,
                                marker="o",
                                label=f"Arm {i+1}",
                            )
                            ax.set_ylabel("Probability mass")
                    else:
                        lo, hi = arm.support
                        if not np.isfinite(lo):
                            lo = arm.mean - 4 * np.sqrt(arm.variance)
                        if not np.isfinite(hi):
                            hi = arm.mean + 4 * np.sqrt(arm.variance)
                        x = np.linspace(lo, hi, 600)
                        ax.plot(x, _pdf(arm, x), label=f"Arm {i+1}")
                        ax.set_ylabel("Continuous density")
                ax.set_xlabel("Reward")
                ax.legend(ncol=2)
                ax.set_title(case["id"])
                if problem.get("dataset") == "cvar-dssat":
                    ax.axvline(
                        problem["upper_bound"],
                        color="black",
                        linestyle=":",
                        label="Known upper bound",
                    )
                    ax.set_xlim(0, problem["upper_bound"] * 1.03)
                    ax.set_xlabel("Dry grain yield (kg/ha)")
                    ax.legend(ncol=2)
                if paper["id"] == "cvar_2021" and "clipped" in name:
                    ax.set_title(
                        "Clipped mixtures: continuous density; boundary atoms omitted"
                    )
                fig.savefig(folder / f"{name}-laws.svg")
                plt.close(fig)
                if paper["id"] == "cvar_2021":
                    from ezmab.evaluation.risk import lower_cvar

                    alpha = np.linspace(0.001, 1, 200)
                    fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
                    for i, arm in enumerate(arms):
                        values = [
                            (
                                lower_cvar(arm.values, a, arm.probabilities)
                                if isinstance(arm, ezmab.FiniteSupport)
                                else clipped_mixture_cvar(arm, a)
                            )
                            for a in alpha
                        ]
                        ax.plot(alpha, values, label=f"Arm {i+1}")
                    ax.set(
                        xlabel="Risk level alpha",
                        ylabel="Lower CVaR",
                        title="Exact distribution CVaR, including boundary atoms",
                    )
                    ax.legend(ncol=2)
                    fig.savefig(folder / f"{name}-cvar.svg")
                    plt.close(fig)


def endpoint_figures(output):
    import matplotlib.pyplot as plt

    for path in sorted(Path(output).rglob("metadata.json")):
        meta = json.loads(path.read_text())
        if not meta.get("complete"):
            continue
        problem = meta["case"]["problem"]
        if not problem.get("gradient_diagnostics") and not meta["case"][
            "id"
        ].startswith("asymptotic-slope"):
            continue
        with np.load(
            path.with_name("statistics.npz"), allow_pickle=False
        ) as data, paper_style():
            fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
            critical = meta["case"]["id"] in (
                "two-arm-critical-rate",
                "ten-arm-critical-rate",
            )
            rates = [
                (r["recipe"].get("parameters", {}).get("eta"), r)
                for r in meta["policies"]
            ]
            if critical:
                reference_eta, reference = min(rates, key=lambda item: item[0])
                reference_level = float(
                    data[f"p{reference['index']}::pseudo_regret::mean"][-1]
                )
            for row in meta["policies"]:
                prefix = f"p{row['index']}::pseudo_regret::"
                values = data[prefix + "final_values"]
                axes[0].hist(
                    values,
                    bins=min(20, max(3, len(values) // 5)),
                    histtype="step",
                    density=True,
                    label=row["label"],
                )
                steps = data["steps"]
                curve = data[prefix + "mean"]
                (line,) = axes[1].plot(steps, curve, label=row["label"])
                eta = row["recipe"].get("parameters", {}).get("eta")
                if critical:
                    for q in (2, 6):
                        axes[1].plot(
                            steps,
                            data[prefix + "quantiles"][q],
                            linestyle="--",
                            color=line.get_color(),
                            alpha=0.4,
                        )
                if meta["case"]["id"] == "ten-arm-critical-rate":
                    axes[0].axvline(
                        reference_level * reference_eta / eta,
                        color=line.get_color(),
                        linestyle=":",
                    )
                if eta and meta["case"]["id"].startswith("asymptotic-slope"):
                    k = len(problem["arms"])
                    slope = (k - 1) / (k * eta)
                    comparator = slope * np.log(steps)
                    comparator += curve[-1] - comparator[-1]
                    axes[1].plot(
                        steps, comparator, linestyle=":", color=line.get_color()
                    )
            if meta["case"]["id"] == "two-arm-critical-rate":
                from experiments.benchmarks import sgb_two_arm_bound

                env = make_environment(
                    problem, meta["horizon"], np.random.default_rng(42)
                )
                gap = float(np.ptp(env.means))
                axes[1].plot(
                    steps,
                    sgb_two_arm_bound(steps, gap, reference_eta),
                    color="black",
                    linestyle=":",
                    label="Theorem 1 bound (smallest eta)",
                )
            axes[0].set(xlabel="Final trajectory regret", ylabel="Empirical density")
            axes[1].set(
                xlabel="Pulls" if critical else "Pulls (log scale)",
                ylabel="Mean pseudo-regret",
                xscale="linear" if critical else "log",
            )
            axes[0].legend(fontsize=8)
            if critical:
                axes[1].legend(fontsize=8)
            fig.suptitle(
                f"{meta['case']['id']} · {meta['runs']} repetitions · T={meta['horizon']:,}"
            )
            fig.savefig(path.with_name("endpoint-diagnostics.svg"))
            plt.close(fig)


def comparator_figures(output):
    import matplotlib.pyplot as plt
    from experiments.benchmarks import (
        finite_cvar_lower_bound,
        confidence_inversion_diagnostic,
    )

    output = Path(output)
    folder = output / "fast_nonparametric_2023" / "diagnostics"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "confidence-inversion.json").write_text(
        json.dumps(confidence_inversion_diagnostic(), indent=2) + "\n"
    )
    for case in ("multinomial-1-alpha-0.1", "multinomial-1-alpha-0.9"):
        for path in (output / "cvar_2021" / case).glob("T*/metadata.json"):
            meta = json.loads(path.read_text())
            if not meta.get("complete"):
                continue
            env = make_environment(
                meta["case"]["problem"], meta["horizon"], np.random.default_rng(42)
            )
            coefficient = finite_cvar_lower_bound(env.arms, env.alpha)
            with np.load(
                path.with_name("statistics.npz"), allow_pickle=False
            ) as data, paper_style():
                fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
                for row in meta["policies"]:
                    ax.semilogx(
                        data["steps"],
                        data[f"p{row['index']}::pseudo_regret::mean"],
                        label=row["label"],
                    )
                ax.semilogx(
                    data["steps"],
                    coefficient * np.log(data["steps"]),
                    "k:",
                    label="Asymptotic coefficient × log(t)",
                )
                ax.set(
                    xlabel="Pulls (log scale)",
                    ylabel="Mean CVaR pseudo-regret",
                    title=case,
                )
                ax.legend(fontsize=9)
                fig.savefig(path.with_name("asymptotic-comparator.svg"))
                plt.close(fig)
                path.with_name("asymptotic-comparator.json").write_text(
                    json.dumps(
                        {
                            "coefficient": coefficient,
                            "alpha": env.alpha,
                            "method": "Finite support quantile enumeration and scalar reverse-KL moment dual. Asymptotic comparator, not a finite-time regret bound.",
                        },
                        indent=2,
                    )
                    + "\n"
                )
    for folder in (output / "extreme_2022").glob("extreme-*"):
        metas = [
            (p, json.loads(p.read_text())) for p in folder.glob("T*/metadata.json")
        ]
        metas = sorted(
            [(p, m) for p, m in metas if m.get("complete")],
            key=lambda item: item[1]["horizon"],
        )
        if not metas:
            continue
        with paper_style():
            fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
            for row in metas[0][1]["policies"]:
                horizons, proxies, pulls = [], [], []
                for path, meta in metas:
                    with np.load(
                        path.with_name("statistics.npz"), allow_pickle=False
                    ) as data:
                        prefix = f"p{row['index']}::"
                        horizons.append(meta["horizon"])
                        proxies.append(data[prefix + "proxy_extreme_regret::mean"][0])
                        pulls.append(
                            data[prefix + "best_arm_pulls::mean"][-1] / meta["horizon"]
                        )
                axes[0].plot(horizons, proxies, marker="o", label=row["label"])
                axes[1].plot(horizons, pulls, marker="o", label=row["label"])
            axes[0].set(
                xlabel="Independently tuned horizon",
                ylabel="Finite-horizon calibrated proxy regret",
            )
            axes[1].set(
                xlabel="Independently tuned horizon",
                ylabel="Mean dominant-arm pull fraction",
            )
            axes[0].legend(fontsize=8)
            fig.suptitle(folder.name)
            fig.savefig(folder / "horizon-comparison.svg")
            plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "directory", type=Path, nargs="?", default=Path(__file__).parent / "results"
    )
    args = parser.parse_args()
    from experiments._runner import plot_case

    for path in sorted(args.directory.rglob("metadata.json")):
        if json.loads(path.read_text()).get("complete"):
            plot_case(path.parent)
    distribution_figures(args.directory)
    endpoint_figures(args.directory)
    comparator_figures(args.directory)
