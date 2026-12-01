"""Parallel paper experiments with compact statistics and explicit comparisons."""

import argparse
import csv
from collections import defaultdict
from functools import partial
import hashlib
import json
from pathlib import Path
from time import perf_counter
import traceback

import numpy as np
from scipy.special import gammaln
from scipy.stats import norm

from ezmab.simulation._monte_carlo import repetitions
from ezmab.simulation.repeated import _software_metadata
from ezmab.simulation.runner import collect
from ._models import make_environment, make_policy, arm_count

ROOT = Path(__file__).parent
QUANTILES = [0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99]


def _digest(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()


def _implementation():
    digest = hashlib.sha256()
    for path in sorted(ROOT.glob("_*.py")):
        digest.update(path.name.encode() + b"\0" + path.read_bytes())
    return digest.hexdigest()


def checkpoints(horizon, requested=()):
    return np.unique(
        np.r_[
            np.linspace(1, horizon, min(101, horizon), dtype=int),
            np.geomspace(1, horizon, min(101, horizon)).astype(int),
            [x for x in requested if 0 < x <= horizon],
            horizon,
        ]
    ).astype(np.int64)


class _Capture:
    def __init__(self, policy, capture):
        self.inner, self.n_arms, self.capture = policy, policy.n_arms, capture
        self.probabilities = None

    def select(self, rng):
        if self.capture and hasattr(self.inner, "probabilities"):
            self.probabilities = self.inner.probabilities.copy()
        return self.inner.select(rng)

    def update(self, arm, reward):
        self.inner.update(arm, reward)

    def reset(self):
        self.inner.reset()


def _trajectory(problem, policy, horizon, *, seed, steps):
    if problem.get("kind") in (
        "suffix_storage",
        "empirical_kinf",
        "quantile_condition",
    ):
        from ._diagnostics import trajectory

        return trajectory(problem, horizon, seed, steps)
    instance_rng = np.random.default_rng(np.random.SeedSequence(seed).spawn(3)[2])
    env = make_environment(problem, horizon, instance_rng)
    objective = problem.get("objective", "mean")
    capture = bool(problem.get("gradient_diagnostics"))
    wrapper = _Capture(policy, capture)
    if hasattr(env, "means"):
        means = env.means
        gaps = means.max() - means
        best = int(means.argmax())
    elif objective == "cvar":
        gaps = env.cvars.max() - env.cvars
        best = int(env.cvars.argmax())
    elif objective == "extreme":
        gaps = np.zeros(env.n_arms)
        best = problem["dominant_arm"]
    else:
        gaps, best = None, None
    counts = np.zeros(env.n_arms, dtype=int)
    revenue = np.zeros(env.n_arms)
    expected = np.zeros(env.n_arms)
    allocations = np.zeros(env.n_arms)
    regret = total = per_violation = per_excess = failure = post = 0.0
    maximum = -np.inf
    saved = defaultdict(list)
    next_step = iter(steps)
    checkpoint = next(next_step)
    if objective == "revenue":
        required = np.divide(
            env.minimum_revenues, means, out=np.zeros_like(means), where=means > 0
        )
    start = perf_counter()

    def record(t, arm, reward, recorded):
        nonlocal regret, total, maximum, per_violation, per_excess, checkpoint, failure, post
        counts[arm] += 1
        total += reward
        maximum = max(maximum, reward)
        if problem.get("kind") == "piecewise":
            current = env.means_at(t)
            regret += current.max() - current[arm]
        elif objective != "extreme":
            regret += gaps[arm]
        if objective == "revenue":
            p = recorded.inner.last_allocation
            revenue[arm] += reward
            expected[:] += p * means
            allocations[:] += p
            per_violation += np.maximum(0, env.minimum_revenues - p * means).sum()
            per_excess += np.maximum(0, p - required) @ gaps
        if capture and recorded.probabilities is not None:
            p = recorded.probabilities
            post += p[best] * (p @ gaps)
            failure += (1 - p[best]) ** 2
        if t + 1 == checkpoint:
            saved["pseudo_regret"].append(regret)
            saved["cumulative_reward"].append(total)
            saved["elapsed_seconds"].append(perf_counter() - start)
            saved["running_maximum"].append(maximum)
            saved["pull_counts"].append(counts.copy())
            if best is not None:
                saved["best_arm_pulls"].append(counts[best])
            if objective == "revenue":
                saved["expected_revenue"].append(expected.copy())
                saved["cumulative_allocations"].append(allocations.copy())
                saved["realized_shortfall"].append(
                    np.maximum(0, (t + 1) * env.minimum_revenues - revenue)
                )
                saved["per_round_violation"].append(per_violation)
                saved["per_round_excess_regret"].append(per_excess)
            if capture and recorded.probabilities is not None:
                saved["failure_sum"].append(failure)
                saved["post_convergence_sum"].append(post)
                saved["best_arm_probability"].append(recorded.inner.probabilities[best])
            checkpoint = next(next_step, None)

    collect(env, wrapper, horizon, seed=seed, record=record)
    return {key: np.asarray(value) for key, value in saved.items()}


def summarize(samples):
    """Independent trajectory is the sampling unit for SE and quantiles."""
    return {
        "mean": samples.mean(axis=0),
        "std": (
            samples.std(axis=0, ddof=1)
            if len(samples) > 1
            else np.full(samples.shape[1:], np.nan)
        ),
        "se": (
            samples.std(axis=0, ddof=1) / np.sqrt(len(samples))
            if len(samples) > 1
            else np.full(samples.shape[1:], np.nan)
        ),
        "quantiles": np.quantile(samples, QUANTILES, axis=0),
        "final_values": samples[:, -1],
    }


def _jsonable(value):
    if isinstance(value, dict):
        return {key: _jsonable(v) for key, v in value.items()}
    if isinstance(value, (np.ndarray, list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, (np.integer, np.floating)):
        value = value.item()
    return None if isinstance(value, float) and not np.isfinite(value) else value


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(_jsonable(value), indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def _checkpoint_archive(directory, metadata):
    archive = directory / "statistics.npz"
    checksum = metadata.get("statistics_sha256")
    if checksum is None:
        return archive if archive.exists() else None
    # Metadata can already describe the staged archive if promotion was interrupted.
    for path in (archive, archive.with_suffix(".npz.tmp")):
        if path.exists() and hashlib.sha256(path.read_bytes()).hexdigest() == checksum:
            return path
    raise ValueError(f"{directory}: checkpoint statistics checksum does not match")


def _case_references(targets, paper, case):
    """Use the published index first and retain extra recipe-specific targets."""

    def key(reference):
        return (
            reference["policy"],
            reference["horizon"],
            reference.get("metric", "pseudo_regret"),
        )

    target_case = case.get("diagnostic_for", case["id"])
    references = {
        key(reference): reference
        for reference in targets
        if reference["paper"] == paper and reference["case"] == target_case
    }
    for reference in case.get("references", []):
        references.setdefault(key(reference), reference)
    return list(references.values())


def _saved_policy_statistics(arrays, index):
    statistics = {}
    prefix = f"p{index}::"
    for key in arrays:
        if key.startswith(prefix) and key.count("::") == 2:
            _, metric, stat = key.split("::")
            statistics.setdefault(metric, {})[stat] = arrays[key]
    return statistics


def _reference_checks(references, label, statistics, steps):
    checks = []
    for reference in references:
        if reference["policy"] != label:
            continue
        check = dict(reference)
        if reference["horizon"] not in steps:
            check["status"] = "not_comparable_horizon"
        else:
            index = int(np.flatnonzero(steps == reference["horizon"])[0])
            metric = reference.get("metric", "pseudo_regret")
            estimate = statistics[metric]["mean"][index]
            se = statistics[metric]["se"][index]
            check.update(estimate=float(estimate), monte_carlo_se=float(se))
            if "std" in statistics[metric]:
                check["run_std"] = float(statistics[metric]["std"][index])
            if not np.isfinite(se):
                check["status"] = "monte_carlo_uncertainty_unavailable"
            elif "std" in reference and len(steps):
                combined = np.sqrt(se**2 + reference["std"] ** 2 / reference["runs"])
                discrepancy = abs(estimate - reference["mean"])
                rounding = reference.get("rounding", 0.05)
                check["status"] = (
                    "within_3_combined_se"
                    if discrepancy <= 3 * combined + rounding
                    else "outside_3_combined_se"
                )
                check["combined_se"] = float(combined)
                check["note"] = (
                    "Descriptive 3-SE check, not an equivalence test or a multiple-comparison guarantee."
                )
            else:
                check["status"] = "reference_uncertainty_unavailable"
        checks.append(check)
    return checks


def _run_specification(case, horizon, runs, seed):
    from .checkpoint import simulation_hash

    return {
        "case": case,
        "horizon": horizon,
        "runs": runs,
        "seed": seed,
        "runner_sha256": _implementation(),
        "software": _software_metadata(),
        "simulation_sha256": simulation_hash(problem=case["problem"]),
    }


def _resume_checkpoint(output, specification, *, resume):
    """Validate an existing checkpoint without changing its files."""
    if not output.exists():
        return None, None
    metadata_file = output / "metadata.json"
    if not resume or not metadata_file.exists():
        raise FileExistsError(
            f"{output}: use --resume for matching checkpoints or choose a fresh output directory"
        )
    previous = json.loads(metadata_file.read_text())
    keys = ("case", "horizon", "runs", "seed", "software")
    compatible = all(
        previous.get(key) == specification[key] for key in (*keys, "simulation_sha256")
    )
    fingerprint_keys = (*keys, "runner_sha256")
    if previous.get("fingerprint_schema", 1) >= 2:
        fingerprint_keys += ("simulation_sha256",)
    intact = previous.get("fingerprint") == _digest(
        {key: previous[key] for key in fingerprint_keys}
    )
    if not compatible or not intact:
        raise FileExistsError(
            f"{output}: checkpoint inputs or numerical code do not match"
        )
    saved = _checkpoint_archive(output, previous)
    if previous["policies"] and saved is None:
        raise ValueError("Checkpoint is missing its statistics archive")
    if saved is not None:
        case = specification["case"]
        steps = checkpoints(specification["horizon"], case.get("checkpoints", []))
        with np.load(saved, allow_pickle=False) as data:
            if not np.array_equal(data["steps"], steps):
                raise ValueError("Checkpoint steps do not match")
            for row in previous["policies"]:
                if row["status"] != "completed":
                    continue
                index = row["index"]
                seeds = data.get(f"p{index}::run_seeds", [])
                if (
                    row["recipe"] != case["policies"][index]
                    or len(seeds) != specification["runs"]
                ):
                    raise ValueError(
                        "Completed checkpoint policy or run seeds do not match"
                    )
    return previous, saved


def run_case(
    case,
    output,
    *,
    horizon,
    runs=100,
    n_jobs=-1,
    seed=42,
    resume=False,
    plots=True,
    references=None,
):
    output = Path(output)
    source_case = case
    if references is None:
        references = source_case.get("references", [])
    if case["problem"].get("dataset") == "cvar-dssat":
        from .crops import prepare_case

        case = prepare_case(case)
    if case["problem"].get("preparation") == "qomax-forced-100":
        from .variants import prepare_forced_qomax

        case = prepare_forced_qomax(case)
    specification = _run_specification(source_case, horizon, runs, seed)
    fingerprint = _digest(specification)
    metadata_file = output / "metadata.json"
    archive = output / "statistics.npz"
    previous, saved = _resume_checkpoint(output, specification, resume=resume)
    output.mkdir(parents=True, exist_ok=True)
    steps = checkpoints(horizon, case.get("checkpoints", []))
    metadata = {
        **specification,
        "fingerprint": fingerprint,
        "steps": steps.tolist(),
        "quantile_levels": QUANTILES,
        "policies": [],
        "complete": False,
        "fingerprint_schema": 2,
    }
    arrays = {"steps": steps}
    if previous is not None:
        metadata = previous
        if saved is not None:
            with np.load(saved, allow_pickle=False) as data:
                arrays = {key: data[key] for key in data.files}
            if saved != archive:
                saved.replace(archive)
        metadata.setdefault("resumed_with", []).append(specification["runner_sha256"])
    rows = {row["index"]: row for row in metadata["policies"]}
    write_json(metadata_file, metadata)
    root_seed = int(
        np.random.SeedSequence(
            [seed, int(_digest(case["id"])[:8], 16), horizon]
        ).generate_state(1, dtype=np.uint64)[0]
    )
    for i, recipe in enumerate(case["policies"]):
        declared_recipe = source_case["policies"][i]
        label = recipe.get("label", recipe["policy"])
        if i in rows and rows[i]["status"] == "completed":
            rows[i]["reference_checks"] = _reference_checks(
                references, label, _saved_policy_statistics(arrays, i), steps
            )
            print(
                f"{case['id']}/{label}: reusing {runs} completed trajectories",
                flush=True,
            )
            continue
        print(f"{case['id']}/{label}: {runs} × {horizon}", flush=True)
        row = {
            "label": label,
            "recipe": declared_recipe,
            "index": i,
            "runner_sha256": specification["runner_sha256"],
        }
        try:
            worker = partial(_trajectory, steps=steps)
            seeds, execution, stream = repetitions(
                worker,
                lambda: case["problem"],
                lambda recipe=recipe: make_policy(recipe, case["problem"], horizon),
                horizon,
                runs,
                root_seed,
                n_jobs,
            )
            trajectories = list(stream)  # Only checkpoint metrics return from workers.
            metrics = {
                key: np.stack([r[key] for r in trajectories]) for key in trajectories[0]
            }
            statistics = {key: summarize(values) for key, values in metrics.items()}
            if case["problem"].get("objective") == "extreme":
                from ._diagnostics import extreme_oracle

                spec = case["problem"]["arms"][case["problem"]["dominant_arm"]]
                expected, quantile = extreme_oracle(
                    json.dumps(spec, sort_keys=True), horizon
                )
                maxima = metrics["running_maximum"][:, -1]
                proxy = (expected - np.quantile(maxima, quantile)) / expected
                rng = np.random.default_rng(root_seed)
                boot = [
                    (expected - np.quantile(rng.choice(maxima, runs), quantile))
                    / expected
                    for _ in range(500)
                ]
                statistics["proxy_extreme_regret"] = {
                    "mean": np.array([proxy]),
                    "bootstrap_95_interval": np.quantile(boot, [0.025, 0.975])[:, None],
                }
                row["extreme_benchmark"] = {
                    "expected_oracle_maximum": expected,
                    "quantile": quantile,
                    "note": "Final-horizon proxy, not mean-maximum regret; bootstrap intervals may be unstable for heavy tails at R=100.",
                }
            if case["problem"].get("objective") == "revenue":
                # Positive parts AFTER averaging: these are not pathwise metrics.
                probe = make_environment(
                    case["problem"], horizon, np.random.default_rng(0)
                )
                target = steps[:, None] * probe.minimum_revenues
                required = np.divide(
                    probe.minimum_revenues,
                    probe.means,
                    out=np.zeros(probe.n_arms),
                    where=probe.means > 0,
                )
                statistics["long_term_violation"] = {
                    "mean": np.maximum(
                        0, target - metrics["expected_revenue"].mean(axis=0)
                    ).sum(axis=-1)
                }
                statistics["long_term_excess_regret"] = {
                    "mean": np.maximum(
                        0,
                        metrics["cumulative_allocations"].mean(axis=0)
                        - steps[:, None] * required,
                    )
                    @ (probe.means.max() - probe.means)
                }
                # Bootstrap whole independent trajectories for nonlinear statistics.
                bootstrap_rng = np.random.default_rng(root_seed)
                for key in ("long_term_violation", "long_term_excess_regret"):
                    boots = []
                    for _ in range(300):
                        index = bootstrap_rng.integers(0, runs, runs)
                        if key == "long_term_violation":
                            values = np.maximum(
                                0,
                                target
                                - metrics["expected_revenue"][index].mean(axis=0),
                            ).sum(axis=-1)
                        else:
                            values = np.maximum(
                                0,
                                metrics["cumulative_allocations"][index].mean(axis=0)
                                - steps[:, None] * required,
                            ) @ (probe.means.max() - probe.means)
                        boots.append(values)
                    statistics[key]["bootstrap_95_interval"] = np.quantile(
                        boots, [0.025, 0.975], axis=0
                    )
            for metric, summaries in statistics.items():
                for stat, values in summaries.items():
                    arrays[f"p{i}::{metric}::{stat}"] = values
            arrays[f"p{i}::run_seeds"] = seeds
            row.update(
                status="completed",
                execution=execution,
                final={
                    key: {
                        stat: value[-1]
                        for stat, value in stats.items()
                        if stat in ("mean", "std", "se")
                    }
                    for key, stats in statistics.items()
                },
                reference_checks=_reference_checks(references, label, statistics, steps),
            )
        except Exception as exc:
            row.update(
                status="failed",
                error=f"{type(exc).__name__}: {exc}",
                traceback=traceback.format_exc(),
            )
        rows[i] = row
        metadata["policies"] = [rows[j] for j in sorted(rows)]
        temporary = archive.with_suffix(".npz.tmp")
        with temporary.open("wb") as handle:
            np.savez_compressed(handle, **arrays)
        metadata["statistics_sha256"] = hashlib.sha256(
            temporary.read_bytes()
        ).hexdigest()
        write_json(metadata_file, metadata)
        temporary.replace(archive)
    metadata["complete"] = all(p["status"] == "completed" for p in metadata["policies"])
    write_json(metadata_file, metadata)
    with (output / "final.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["policy", "metric", "coordinate", "mean", "std", "se"])
        for row in metadata["policies"]:
            for metric, final in row.get("final", {}).items():
                # The archive retains nonfinite values represented as null in JSON.
                stats = {
                    stat: arrays[f"p{row['index']}::{metric}::{stat}"][-1]
                    for stat in final
                }
                for j, value in enumerate(np.atleast_1d(stats["mean"])):
                    writer.writerow(
                        [
                            row["label"],
                            metric,
                            j,
                            value,
                            np.atleast_1d(stats.get("std", [np.nan]))[
                                min(
                                    j,
                                    len(np.atleast_1d(stats.get("std", [np.nan]))) - 1,
                                )
                            ],
                            np.atleast_1d(stats.get("se", [np.nan]))[
                                min(
                                    j, len(np.atleast_1d(stats.get("se", [np.nan]))) - 1
                                )
                            ],
                        ]
                    )
    if plots and any(p["status"] == "completed" for p in metadata["policies"]):
        plot_case(output)
    return metadata


def plot_case(directory):
    from ezmab.plotting import paper_style
    import matplotlib.pyplot as plt

    directory = Path(directory)
    meta = json.loads((directory / "metadata.json").read_text())
    objective = meta["case"]["problem"].get("objective", "mean")
    kind = meta["case"]["problem"].get("kind")
    metrics = (
        ["running_maximum", "best_arm_pulls"]
        if objective == "extreme"
        else ["pseudo_regret", "elapsed_seconds"]
    )
    if objective == "revenue":
        metrics = [
            "per_round_excess_regret",
            "per_round_violation",
            "long_term_excess_regret",
            "long_term_violation",
        ]
    if kind == "suffix_storage":
        metrics = ["stored_values", "harmonic_prediction"]
    elif kind == "empirical_kinf":
        metrics = ["empirical_kinf", "model_kinf"]
    elif kind == "quantile_condition":
        metrics = ["kinf_vary_rho", "kinf_vary_alpha"]
    if meta["case"]["problem"].get("gradient_diagnostics"):
        metrics = [
            "pseudo_regret",
            "failure_sum",
            "post_convergence_sum",
            "best_arm_probability",
        ]
    with np.load(
        directory / "statistics.npz", allow_pickle=False
    ) as data, paper_style():
        fig, axes = plt.subplots(
            1, len(metrics), figsize=(6 * len(metrics), 4), layout="constrained"
        )
        for ax, metric in zip(np.atleast_1d(axes), metrics):
            for row in meta["policies"]:
                prefix = f"p{row['index']}::{metric}::"
                if prefix + "mean" not in data:
                    continue
                center = data[prefix + "mean"]
                x = (
                    data[
                        f"p{row['index']}::{'rho' if metric.endswith('rho') else 'alpha'}::mean"
                    ]
                    if kind == "quantile_condition"
                    else data["steps"]
                )
                (line,) = ax.plot(x, center, label=row["label"], linewidth=1.5)
                line.set_color(plt.get_cmap("tab10")(row["index"] % 10))
                line.set_linestyle(("-", "--", "-.", ":")[row["index"] % 4])
                if prefix + "quantiles" in data:
                    lower, upper = data[prefix + "quantiles"][
                        [1, 7] if objective == "cvar" else [2, 6]
                    ]
                    ax.fill_between(x, lower, upper, color=line.get_color(), alpha=0.1)
                elif prefix + "bootstrap_95_interval" in data:
                    ax.fill_between(
                        data["steps"],
                        *data[prefix + "bootstrap_95_interval"],
                        color=line.get_color(),
                        alpha=0.1,
                    )
            ax.set(
                xlabel="Pulls",
                ylabel=metric.replace("_", " "),
                title=(
                    "Mean; 10–90% trajectory quantiles"
                    if objective != "revenue" or not metric.startswith("long_term")
                    else "Aggregate; 95% trajectory bootstrap interval"
                ),
            )
            ax.grid(axis="y", alpha=0.2)
            if objective == "cvar":
                ax.set_title("Mean; 5–95% trajectory quantiles")
            if metric == "pseudo_regret":
                ax.set_ylabel(
                    "CVaR pseudo-regret"
                    if objective == "cvar"
                    else (
                        "Dynamic pseudo-regret"
                        if kind == "piecewise"
                        else "Pseudo-regret"
                    )
                )
            elif metric == "elapsed_seconds":
                ax.set_ylabel("Wall time per trajectory (seconds)")
            if kind == "quantile_condition":
                ax.axhline(
                    data["p0::model_kinf::mean"][0],
                    color="black",
                    linestyle="--",
                    label="Model K-inf",
                )
                ax.set_xlabel("rho" if metric.endswith("rho") else "alpha")
                ax.set_title("Deterministic probability quadrature")
        np.atleast_1d(axes)[0].legend(fontsize=8)
        fig.suptitle(
            f"{meta['case']['id']} · {meta['runs']} repetitions · T={meta['horizon']:,}"
        )
        if kind == "quantile_condition":
            fig.suptitle(
                f"{meta['case']['id']} · deterministic quadrature (512 probability nodes)"
            )
        fig.savefig(directory / "curves.svg")
        plt.close(fig)


def run_manifest(
    path,
    *,
    output=None,
    runs=100,
    horizon_cap=2000,
    paper_budget=False,
    n_jobs=-1,
    seed=42,
    cases=None,
    resume=False,
    plots=True,
):
    path = Path(path)
    manifest = json.loads(path.read_text())
    output = (
        Path(output) if output else ROOT.parent / "outputs" / "papers" / manifest["id"]
    )
    requested = set(cases or [])
    unknown = requested - {case["id"] for case in manifest["cases"]}
    if unknown:
        raise ValueError(f"Unknown experiment cases: {', '.join(sorted(unknown))}")
    selected = [c for c in manifest["cases"] if not requested or c["id"] in requested]
    if not selected:
        raise ValueError("no experiment cases match the filters")
    targets = json.loads((ROOT / "paper_targets.json").read_text())["targets"]
    plan = []
    for case in selected:
        if case.get("blocked"):
            plan.append((case, [], []))
            continue
        horizons = case.get("horizons", [case["paper_horizon"]])
        if not paper_budget:
            horizons = sorted(set(min(t, horizon_cap) for t in horizons))
        references = _case_references(targets, manifest["id"], case)
        plan.append((case, horizons, references))
        for horizon in horizons:
            destination = output / case["id"] / f"T{horizon}"
            if destination.exists():
                _resume_checkpoint(
                    destination,
                    _run_specification(case, horizon, runs, seed),
                    resume=resume,
                )

    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "manifest.json", manifest)
    rows = []
    for case, horizons, references in plan:
        if case.get("blocked"):
            rows.append(
                {"case": case["id"], "status": "blocked", "reason": case["blocked"]}
            )
            continue
        for horizon in horizons:
            result = run_case(
                case,
                output / case["id"] / f"T{horizon}",
                horizon=horizon,
                runs=runs,
                n_jobs=n_jobs,
                seed=seed,
                resume=resume,
                plots=plots,
                references=references,
            )
            rows.append(
                {
                    "case": case["id"],
                    "horizon": horizon,
                    "paper_horizon": case["paper_horizon"],
                    "status": "completed" if result["complete"] else "failed",
                    "policies": result["policies"],
                    "budget": (
                        "paper"
                        if horizon in case.get("horizons", [case["paper_horizon"]])
                        else "reduced"
                    ),
                }
            )
        write_json(output / "summary.json", rows)
    write_json(output / "summary.json", rows)
    lines = [
        f"# {manifest['title']}: reproduction report",
        "",
        f"Requested repetitions: {runs}. Parallel trajectory workers: {n_jobs}. Seed: {seed}.",
        "",
        "Completion means executable simulation, not confirmation of a paper finding. Numerical comparisons require matched settings and horizons.",
        "",
        "| Case | Horizon | Execution | Numerical comparison |",
        "| --- | ---: | --- | --- |",
    ]
    for row in rows:
        checks = [
            check["status"]
            for p in row.get("policies", [])
            for check in p.get("reference_checks", [])
        ]
        comparison = (
            ", ".join(f"{s}: {checks.count(s)}" for s in sorted(set(checks)))
            if checks
            else "No numeric paper target available"
        )
        if row.get("horizon", 0) < row.get("paper_horizon", 0):
            comparison = (
                "Reduced horizon; final paper values not directly comparable. "
                + comparison
            )
        if row["status"] == "blocked":
            comparison = row["reason"]
        lines.append(
            f"| {row['case']} | {row.get('horizon', '—')} | {row['status']} | {comparison} |"
        )
        for p in row.get("policies", []):
            if p["status"] == "failed":
                lines += ["", f"{row['case']} / {p['label']}: `{p['error']}`", ""]
    lines += [
        "",
        "Runtime is measured per instrumented trajectory under concurrent execution; published wall times cannot be compared directly across hardware/implementations.",
        "With 100 repetitions, rare-event and 1%/99% quantile estimates are particularly unstable. A discrepancy alone does not establish an implementation bug.",
    ]
    (output / "REPORT.md").write_text("\n".join(lines) + "\n")
    return rows


def main(manifest):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--runs", type=int, default=100)
    parser.add_argument("--jobs", type=int, default=-1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--horizon", type=int, default=2000, help="Review horizon cap")
    parser.add_argument(
        "--paper-budget",
        action="store_true",
        help="Use the full horizon(s) in the paper",
    )
    parser.add_argument("--case", action="append")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--no-plots", action="store_true")
    parser.add_argument("--list", action="store_true")
    args = parser.parse_args()
    if args.runs < 1 or args.horizon < 2 or args.jobs == 0 or args.jobs < -1:
        parser.error("runs positive, horizon at least two, jobs -1 or positive")
    if args.list:
        for case in json.loads(Path(manifest).read_text())["cases"]:
            print(
                case["id"], "—", case["locator"], "—", case.get("blocked", "runnable")
            )
        return
    rows = run_manifest(
        manifest,
        output=args.output,
        runs=args.runs,
        horizon_cap=args.horizon,
        paper_budget=args.paper_budget,
        n_jobs=args.jobs,
        seed=args.seed,
        cases=args.case,
        resume=args.resume,
        plots=not args.no_plots,
    )
    return int(any(row["status"] == "failed" for row in rows))
