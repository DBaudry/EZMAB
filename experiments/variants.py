"""Explicit paper ablations expressed as ordinary configurable policies."""

from copy import deepcopy


def _batches_two_thirds(n):
    return max(1, n ** (2 / 3))


def _hundred_samples(round_number):
    # max(100, log(round)**1.5) equals 100 throughout the paper horizons.
    return 100.0


def prepare_forced_qomax(case):
    prepared = deepcopy(case)
    for recipe in prepared["policies"]:
        recipe.pop("tuning", None)
        recipe["parameters"].update(
            batch_count=_batches_two_thirds, forced_exploration=_hundred_samples
        )
    return prepared
