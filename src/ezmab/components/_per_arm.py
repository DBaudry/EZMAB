"""Broadcast shared components, or accept an explicit component per arm."""


def per_arm(component, n_arms):
    values = tuple(component) if isinstance(component, (list, tuple)) else (component,)*n_arms
    if len(values) != n_arms or not all(callable(value) for value in values):
        raise ValueError("supply a callable component or one callable per arm")
    return values
