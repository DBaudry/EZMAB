"""Expand compact crop-data recipes into standard finite-support reward laws."""

from copy import deepcopy
from functools import lru_cache
from pathlib import Path
import numpy as np


@lru_cache(maxsize=1)
def cvar_crop_data():
    with np.load(
        Path(__file__).with_name("data") / "dssat-cvar.npz", allow_pickle=False
    ) as data:
        return [(data[f"values_{i}"], data[f"counts_{i}"]) for i in range(7)]


def prepare_case(case):
    if case["problem"].get("dataset") != "cvar-dssat":
        return case
    prepared = deepcopy(case)
    problem = prepared["problem"]
    indices = problem.pop("arm_indices")
    problem.pop("dataset")
    if len(indices) != problem["n_arms"]:
        raise ValueError("Crop arm indices and arm count differ")
    data = cvar_crop_data()
    problem["arms"] = [
        {
            "distribution": "FiniteSupport",
            "parameters": {
                "values": data[i][0],
                "probabilities": data[i][1] / data[i][1].sum(),
            },
        }
        for i in indices
    ]
    return prepared
