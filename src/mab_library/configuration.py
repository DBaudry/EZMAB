"""Construct public policies and models from explicit JSON-compatible recipes.

Recipes use a fixed public registry, with no imports or expressions evaluated.
Store the recipe alongside results to preserve all modeling assumptions.
"""

from inspect import isclass, isabstract

from . import components, distributions, policies
from .policies.base import Policy


def _recipe(spec, key):
    if not isinstance(spec, dict) or set(spec) - {key, "parameters"} or key not in spec:
        raise ValueError(f"recipe must contain '{key}' and optional 'parameters'")
    name, parameters = spec[key], spec.get("parameters", {})
    if not isinstance(name, str) or not isinstance(parameters, dict):
        raise ValueError("recipe name must be a string and parameters an object")
    return name, {key: _value(value) for key, value in parameters.items()}


def _value(value):
    if isinstance(value, dict):
        if "component" in value:
            return build_component(value)
        if "distribution" in value:
            return build_distribution(value)
        return {key: _value(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_value(item) for item in value]
    return value


def build_component(spec):
    name, parameters = _recipe(spec, "component")
    protocols = {"ConfidenceBound", "Divergence", "EmpiricalDivergence", "Posterior"}
    if name not in components.__all__ or name in protocols:
        raise ValueError(f"unknown concrete component: {name}")
    return getattr(components, name)(**parameters)


def build_distribution(spec):
    name, parameters = _recipe(spec, "distribution")
    if name not in distributions.__all__ or name == "RewardDistribution":
        raise ValueError(f"unknown reward distribution: {name}")
    return getattr(distributions, name)(**parameters)


def build_policy(spec, n_arms):
    name, parameters = _recipe(spec, "policy")
    cls = getattr(policies, name, None) if name in policies.__all__ else None
    if not isclass(cls) or not issubclass(cls, Policy) or isabstract(cls):
        raise ValueError(f"unknown concrete policy: {name}")
    if "n_arms" in parameters:
        raise ValueError("n_arms is supplied by the experiment")
    return cls(n_arms, **parameters)
