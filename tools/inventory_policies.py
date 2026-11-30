#!/usr/bin/env python3
"""Audit policy entry points without importing or executing historical code.

The manifest is committed; Context and the optional external SGB checkout are
read only. Notebook cells are checked separately for policy entry points.
"""

import argparse
import ast
import hashlib
import json
import warnings
from pathlib import Path

SIMPLE = {
    "DummyPolicy": "RandomPolicy",
    "RandomPolicy": "RandomPolicy",
    "ExploreCommit": "ExploreThenCommit",
    "UCB1": "UCB",
    "R_UCB_LT": "RobustUCB",
    "MOSS": "MOSS",
    "UCB_Tuned": "UCBTuned",
    "BESA": "BESA",
    "SSMC": "SSMC",
    "SSMC_star": "SSMCStar",
    "RB_SDA": "RBSDA",
    "LB_SDA": "LBSDA",
    "WR_SDA": "WRSDA",
    "IB_SDA": "IBSDA",
    "LDS_SDA": "LDSSDA",
    "LB": "LBSDA",
    "LDS": "LDSSDA",
    "SSMC_BESA_step": "WRSDA",
    "SSMC_draw_time": "RBSDA",
    "SSMC_id_chunks": "IBSDA",
    "vanilla_bootstrap": "BootstrapThompsonSampling",
    "Bootstrapped_TS": "BootstrapThompsonSampling",
    "PHE": "PHE",
    "ReBoot": "ReBoot",
    "ReBootG": "ReBootG",
    "IMED": "IMED",
    "empirical_IMED": "EmpiricalIMED",
    "empirical_KL_UCB": "EmpiricalKLUCB",
    "kl_ucb": "KLUCB",
    "kl_ucb_bs": "KLUCB",
    "klUCB": "KLUCB",
    "KL_UCB": "EmpiricalKLUCB",
    "KL_UCB_proxy": "CachedEmpiricalKLUCB",
    "MED": "EmpiricalMED",
    "MED_exp": "MED",
    "Generic_MED": "EmpiricalMED",
    "NPTS": "NPTS",
    "non_parametric_TS": "NPTS",
    "NPTS_star": "NPTSStar",
    "BDS": "BDS",
    "QDS": "QDS",
    "RDS": "RDS",
    "Generalized_NPTS": "GeneralizedNPTS",
    "h_NPTS": "HNPTS",
    "h_MED": "HMED",
    "DS": "ConstrainedDS",
    "TS_binarized": "BinarizedThompsonSampling",
    "SGB": "SGB",
    "SGB_decay": "ScheduledSGB",
    "SAMBA": "SAMBA",
    "CVAR_NPTS": "CVaRNPTS",
    "CVAR_NPTSb": "CVaRBootstrap",
    "CVAR_multinomial_TS": "CVaRThompsonSampling",
    "Brown_UCB": "BrownUCB",
    "Marab": "MARAB",
    "CVAR_UCB": "CVaRUCB",
    "CVAR_RB_SDA": "CVaRRBSDA",
    "RB_SDA_UB": "UpperBonusRBSDA",
    "Uniform_Exploration": "UniformExploration",
    "Threshold_Ascent": "ThresholdAscent",
    "ExtremeHunter": "ExtremeHunter",
    "ExtremeETC": "ExtremeETC",
    "ETC": "ExtremeExploreThenCommit",
    "simple_ETC": "SimpleExtremeETC",
    "MoMax_ETC": "MoMaxETC",
    "QoMax_ETC": "QoMaxETC",
    "MaxMedian": "MaxMedian",
    "MoMax_SDA": "MoMaxSDA",
    "QoMax_SDA": "QoMaxSDA",
    "SMAX": "SMAX",
    "EXP3S": "EXP3S",
    "REXP3": "RestartedEXP3",
    "DTS": "DiscountedThompsonSampling",
    "DTS_gaussian": "DiscountedThompsonSampling",
    "SW_TS": "SlidingWindowThompsonSampling",
    "SW_TS_gaussian": "SlidingWindowThompsonSampling",
    "CUSUM": "CUSUMUCB",
    "M_UCB": "MonitoredUCB",
    "SW_UCB": "SlidingWindowUCB",
    "SW_klUCB": "SlidingWindowKLUCB",
    "D_UCB": "DiscountedUCB",
    "D_klUCB": "DiscountedKLUCB",
    "LB_SDA_LM": "LimitedMemorySDA",
    "LB_SDA_baseline": "SlidingWindowSDA",
    "IDS_approx": "BernoulliIDS",
    "IDS_sample": "BernoulliIDS",
    "VIDS_approx": "GaussianVIDS",
    "Index_Policy": "IndexPolicy",
    "Index_Policy_Binarized": "BinarizedPolicy",
    "Index_Policy_Discount": "ForgettingIndexPolicy",
}
NON_POLICY_T = {
    "__init__",
    "MC",
    "MC_regret",
    "multiprocess_MC",
    "regret",
    "init_lists",
}


def parse_source(source):
    # Keep old notebook/docstring escapes unchanged; this audit never executes them.
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore", message="invalid escape sequence", category=DeprecationWarning
        )
        warnings.filterwarnings(
            "ignore", message="invalid escape sequence", category=SyntaxWarning
        )
        return ast.parse(source)


def entry_points(tree):
    for cls in ast.walk(tree):
        if isinstance(cls, ast.ClassDef):
            for method in cls.body:
                if isinstance(method, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    args = {a.arg for a in method.args.args}
                    if (
                        "T" in args and method.name not in NON_POLICY_T
                    ) or method.name == "play":
                        yield cls, method


def mapping(path, cls, method):
    name = method.name
    target, parameters, notes, kind = SIMPLE.get(name), {}, [], "policy"
    linear = cls.name == "LinMAB"
    nonstationary = "LB-SDA" in str(path) or "lbsda_project" in str(path)
    bounded_binary = any(s in cls.name for s in ("TruncGaussian", "Bimod", "CBTG"))
    if name in ("TS", "TS_star"):
        target = (
            "LinearThompsonSampling"
            if linear
            else (
                "BinarizedThompsonSampling"
                if bounded_binary
                else (
                    "BernoulliThompsonSampling"
                    if "Bernoulli" in cls.name or cls.name == "GenericMAB"
                    else (
                        "ExponentialThompsonSampling"
                        if "Exponential" in cls.name
                        else (
                            "PoissonThompsonSampling"
                            if "Poisson" in cls.name
                            else (
                                "FiniteThompsonSampling"
                                if "Multinomial" in cls.name
                                else (
                                    "RademacherThompsonSampling"
                                    if "Rade" in cls.name
                                    else "GaussianThompsonSampling"
                                )
                            )
                        )
                    )
                )
            )
        )
        if name == "TS_star":
            parameters["star"] = True
        if "Information_Directed_Sampling" in str(path) and "Gaussian" in cls.name:
            parameters["prior_precision"] = 1.0
        if "Information_Directed_Sampling" in str(path) and not linear:
            parameters["initial_pulls"] = 0
    if name == "IMED" and bounded_binary:
        target = "BinarizedIMED"
    if name in ("GPUCB", "Tuned_GPUCB"):
        target = "LinearGPUCB" if linear else "GPUCB"
        if name == "Tuned_GPUCB":
            parameters["tuned"] = 0.9
    if name == "BayesUCB":
        target = "LinearBayesUCB" if linear else "BayesUCB"
        if not linear:
            parameters["initial_pulls"] = 0
            parameters["posterior"] = {
                "component": (
                    "BetaBernoulliPosterior"
                    if "Bernoulli" in cls.name
                    else "GaussianPosterior"
                ),
                "parameters": (
                    {} if "Bernoulli" in cls.name else {"prior_precision": 1.0}
                ),
            }
    if name == "LinUCB":
        target = "LinearUCB"
        parameters["ridge"] = 0.001
    if linear and name != "LinUCB":
        parameters.update(prior_mean=1.0, prior_precision=0.1)
    if name in ("KG", "KG_star", "Approx_KG_star"):
        target = (
            "BernoulliKnowledgeGradient"
            if "Bernoulli" in cls.name
            else "GaussianKnowledgeGradient"
        )
        parameters["optimized"] = name != "KG"
    if name == "VIDS_sample":
        target = (
            "LinearVIDS"
            if linear
            else "BernoulliIDS" if "Bernoulli" in cls.name else "GaussianVIDS"
        )
        parameters["variance"] = True if target == "BernoulliIDS" else None
        if parameters["variance"] is None:
            parameters.pop("variance")
    if name == "IDS":
        target = "FiniteModelIDS"
    if name in ("IDS_approx", "VIDS_approx"):
        parameters["method"] = "grid"
    if name in ("DTS", "SW_TS"):
        parameters["posterior"] = {"component": "BetaBernoulliPosterior"}
    if nonstationary and name in ("LB_SDA", "RB_SDA", "LB_SDA_baseline"):
        target = "SlidingWindowSDA"
        parameters.update(diversity=name == "LB_SDA", random_blocks=name == "RB_SDA")
    if nonstationary and name == "Index_Policy":
        target = "ForgettingIndexPolicy"
        notes.append(
            "Window optional in source; IndexPolicy covers the stationary callback case."
        )
    if name == "MED_exp":
        parameters.update(count_correction=True, initial_pulls=10)
    if name == "MED" and cls.name == "GenericMAB":
        parameters["cache_tolerance"] = 0.01
    if name == "MED" and cls.name in ("GaussianMAB", "BetaBernoulliMAB"):
        target = "MED"
        if cls.name == "BetaBernoulliMAB":
            parameters["divergence"] = {"component": "BernoulliKL"}
    if cls.name == "RadeMAB":
        if name == "MED":
            target = "MED"
            parameters["divergence"] = {"component": "AffineDivergence"}
        if name == "UCB1":
            parameters["exploration"] = 2.0
        if name == "SAMBA":
            parameters["reward_transform"] = {
                "component": "AffineReward",
                "parameters": {"scale": 0.5, "offset": 0.5},
            }
    if name == "PHE" and bounded_binary:
        parameters["artificial_offset"] = 0
    if name == "SSMC" and "Bernoulli" in cls.name:
        parameters["bernoulli_shortcut"] = True
    if name in ("kl_ucb", "kl_ucb_bs", "klUCB", "IMED"):
        divergence = (
            "BernoulliKL"
            if "Bernoulli" in cls.name or name == "klUCB"
            else (
                "ExponentialKL"
                if "Exponential" in cls.name
                else "PoissonKL" if "Poisson" in cls.name else None
            )
        )
        if divergence and target != "BinarizedIMED":
            parameters["divergence"] = {"component": divergence}
    if name.startswith("Index_Policy"):
        kind = "framework"
        notes.append(
            "User callback and initial-pull/history choices are explicit constructor inputs."
        )
    if name == "play":
        target = {
            "LagrangeBwK": "LagrangeBwK",
            "BanditQ": "BanditQ",
            "ETC": "RevenueETC",
            "ETCAnytime": "AnytimeRevenueETC",
            "Fair": "MinimumRevenueAllocation",
            "Bandit": "RevenueBanditPolicy",
            "FairBandit": "FairRevenuePolicy",
            "GeneralAlgo": "Policy",
        }[cls.name]
        if cls.name == "Fair":
            kind = "component"
        if cls.name == "GeneralAlgo":
            kind = "abstract"
        if cls.name == "LagrangeBwK":
            parameters["variant"] = "archived"
            notes.append(
                "Historical adaptation retained explicitly; the default corrects the "
                "dual update order, resource scaling, time resource and payoff range."
            )
    if target is None:
        raise ValueError(f"Unmapped policy: {path}:{cls.name}.{name}")
    if name in ("kl_ucb", "kl_ucb_bs"):
        notes.append(
            "One confidence solver replaces alternate root solvers; boundary KL values are corrected."
        )
    if name in (
        "Bootstrapped_TS",
        "CVAR_multinomial_TS",
        "ETC",
        "MoMax_ETC",
        "QoMax_ETC",
    ):
        notes.append(
            "Supply the historical prior/support/statistic/batch parameters explicitly."
        )
    if name in ("SGB_decay",):
        notes.append("Pass the learning-rate schedule explicitly.")
    if name in ("TS", "TS_star") and "Gaussian" in cls.name:
        notes.append(
            "Supply known per-arm observation_variance explicitly; default variance is one. Mixture wrappers intentionally use a misspecified Gaussian posterior."
        )
    if name in ("DTS_gaussian", "SW_TS_gaussian"):
        notes.append(
            "Source proper Gaussian mu_0, sigma_0 and noise sigma are explicit posterior inputs; default Gaussian TS remains improper with unit observation variance."
        )
    if name in ("SW_UCB", "D_UCB", "SW_klUCB", "D_klUCB"):
        notes.append(
            "Pass confidence and budget explicitly to reproduce source exploration constants; maintained default budget is log(effective sample size)."
        )
    if name in ("SSMC_BESA_step", "SSMC_draw_time", "SSMC_id_chunks", "LB", "LDS"):
        notes.append(
            "get_SSMC_leader has the same count/reward/tie rule as the maintained SDA leader; pass source exploration function explicitly."
        )
    if name in ("KG_star", "Approx_KG_star"):
        notes.append(
            "Archived approximation, with finite guards for zero gaps; no claim of an exact optimized KG solution."
        )
    return {"kind": kind, "target": target, "parameters": parameters, "notes": notes}


def scan(root, label="Context"):
    records, parse_failures, notebooks = [], [], []
    for path in sorted(root.rglob("*.py")):
        if ".git" in path.parts:
            continue
        try:
            tree = parse_source(path.read_text())
        except (SyntaxError, UnicodeDecodeError) as error:
            parse_failures.append(
                {
                    "source": str(Path(label) / path.relative_to(root)),
                    "reason": str(error),
                }
            )
            continue
        for cls, method in entry_points(tree):
            source = ast.get_source_segment(path.read_text(), method)
            records.append(
                {
                    "source": str(Path(label) / path.relative_to(root)),
                    "class": cls.name,
                    "method": method.name,
                    "line": method.lineno,
                    "sha256": hashlib.sha256(source.encode()).hexdigest(),
                    **mapping(path, cls, method),
                }
            )
    for path in sorted(root.rglob("*.ipynb")):
        notebook = json.loads(path.read_text())
        for number, cell in enumerate(notebook.get("cells", [])):
            if cell.get("cell_type") != "code":
                continue
            try:
                tree = parse_source("".join(cell.get("source", [])))
            except SyntaxError:
                continue  # exploratory/magic/incomplete cells are not executable policies
            for cls, method in entry_points(tree):
                notebooks.append(
                    {
                        "source": str(Path(label) / path.relative_to(root)),
                        "cell": number,
                        "class": cls.name,
                        "method": method.name,
                        **mapping(path, cls, method),
                    }
                )
    return records, parse_failures, notebooks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--context", type=Path, default=Path("Context"))
    parser.add_argument("--sgb", type=Path)
    parser.add_argument(
        "--output", type=Path, default=Path("docs/policy_inventory.json")
    )
    args = parser.parse_args()
    records, errors, notebooks = scan(args.context)
    if args.sgb:
        extra, failures, nb = scan(args.sgb, "external/SGB")
        records += extra
        errors += failures
        notebooks += nb
    payload = {
        "schema_version": 1,
        "policy_entry_points": records,
        "notebook_policy_entry_points": notebooks,
        "parse_failures": errors,
        "scope": "All class policy methods accepting T, plus revenue play methods; helpers, drivers, distribution wrappers and unfinished notebook derivations are documented separately.",
    }
    args.output.write_text(json.dumps(payload, indent=2) + "\n")
    print(
        f"{len(records)} mapped entry points; {len(notebooks)} notebook policies; {len(errors)} parse failures"
    )


if __name__ == "__main__":
    main()
