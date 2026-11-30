"""Regression against original allocation equations, independent of new helpers."""

import json
from pathlib import Path
import numpy as np
import pytest
from mab_library import BanditQ, LagrangeBwK

DATA = json.loads(
    (Path(__file__).parent / "fixtures/allocation_reference.json").read_text()
)


@pytest.mark.parametrize("case", DATA["cases"], ids=lambda case: case["policy"])
def test_allocation_matches_archived_play_update_trace(case):
    cls = {"BanditQ": BanditQ, "LagrangeBwK": LagrangeBwK}[case["policy"]]
    parameters = {"variant": "archived"} if case["policy"] == "LagrangeBwK" else {}
    policy = cls(
        2, case["minimum_revenues"], horizon=case["horizon_parameter"], **parameters
    )
    rng = np.random.default_rng(case["seed"])
    for step in case["steps"]:
        arm = policy.select(rng)
        assert arm == step["arm"]
        np.testing.assert_allclose(
            policy.last_allocation, step["allocation"], rtol=2e-6, atol=2e-8
        )
        policy.update(arm, step["reward"])
