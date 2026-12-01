"""Version the numerical computation separately from reports and recovery code."""

import ast
import hashlib
from pathlib import Path
import subprocess

ROOT = Path(__file__).parent


def _read(relative, revision=None):
    if revision is None:
        return (ROOT / relative).read_bytes()
    return subprocess.run(
        ["git", "show", f"{revision}:experiments/{relative}"],
        cwd=ROOT.parent,
        check=True,
        capture_output=True,
    ).stdout


def simulation_hash(revision=None, *, problem=None):
    """Hash the fixed runner's numerical functions, inputs and direct helpers.

    An optional revision is used only for explicitly upgrading older checkpoints.
    Ordinary experiment execution and resumption need no Git checkout.
    """
    tree = ast.parse(_read("_runner.py", revision))
    names = {"_trajectory", "_Capture", "checkpoints", "summarize", "_digest"}
    dependencies = {
        "np",
        "collect",
        "perf_counter",
        "partial",
        "defaultdict",
        "make_environment",
        "make_policy",
        "repetitions",
        "arm_count",
    }
    nodes = []
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in names:
            nodes.append(node)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            if any((a.asname or a.name) in dependencies for a in node.names):
                nodes.append(node)
        elif isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == "QUANTILES" for t in node.targets
        ):
            nodes.append(node)
        if isinstance(node, ast.FunctionDef) and node.name == "run_case":
            for assignment in ast.walk(node):
                if isinstance(assignment, ast.Assign) and any(
                    isinstance(t, ast.Name) and t.id == "root_seed"
                    for t in assignment.targets
                ):
                    nodes.append(assignment)
            for block in ast.walk(node):
                if isinstance(block, ast.Try) and any(
                    isinstance(s, ast.Assign)
                    and any(
                        isinstance(t, ast.Name) and t.id == "trajectories"
                        for t in s.targets
                    )
                    for s in block.body
                ):
                    # Sampling, aggregation and nonlinear benchmark calculations;
                    # exclude the final metadata/reference-check row update.
                    nodes.extend(
                        s
                        for s in block.body
                        if not (
                            isinstance(s, ast.Expr)
                            and isinstance(s.value, ast.Call)
                            and isinstance(s.value.func, ast.Attribute)
                            and isinstance(s.value.func.value, ast.Name)
                            and s.value.func.value.id == "row"
                            and s.value.func.attr == "update"
                        )
                    )
    digest = hashlib.sha256(
        ast.dump(
            ast.Module(body=nodes, type_ignores=[]), include_attributes=False
        ).encode()
    )
    for name in ("_models.py", "_diagnostics.py", "data/dssat.npz"):
        digest.update(name.encode() + b"\0" + _read(name, revision))
    if problem and problem.get("dataset") == "cvar-dssat":
        for name in ("crops.py", "data/dssat-cvar.npz"):
            digest.update(name.encode() + b"\0" + _read(name, revision))
    if problem and problem.get("preparation") == "qomax-forced-100":
        digest.update(b"variants.py\0" + _read("variants.py", revision))
    return digest.hexdigest()


def upgrade_legacy(directory, revision):
    """Attach a numerical hash only after checking against a committed source."""
    import json

    original = simulation_hash(revision)
    if original != simulation_hash():
        raise ValueError("Committed and current numerical computations differ")
    digest = hashlib.sha256()
    for name in sorted(p.name for p in ROOT.glob("_*.py")):
        digest.update(name.encode() + b"\0" + _read(name, revision))
    legacy = digest.hexdigest()
    from ezmab.simulation.repeated import _software_metadata

    implementation = _software_metadata()["implementation_sha256"]
    count = 0
    for path in Path(directory).rglob("metadata.json"):
        metadata = json.loads(path.read_text())
        if "simulation_sha256" in metadata:
            continue
        if (
            metadata["runner_sha256"] != legacy
            or metadata["software"]["implementation_sha256"] != implementation
        ):
            raise ValueError(
                f"{path}: source hashes do not match the verified revision"
            )
        metadata["simulation_sha256"] = original
        metadata["verified_simulation_revision"] = revision
        metadata["fingerprint_schema"] = 1
        data_file = path.with_name("statistics.npz")
        if data_file.exists():
            import numpy as np

            with np.load(data_file, allow_pickle=False) as data:
                for key in data.files:
                    data[key]  # Verify ZIP checksums and numeric deserialization.
            metadata["statistics_sha256"] = hashlib.sha256(
                data_file.read_bytes()
            ).hexdigest()
        temporary = path.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(metadata, indent=2) + "\n")
        temporary.replace(path)
        count += 1
    return count
