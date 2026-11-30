"""Random allocation and explore-then-commit action rules."""

from mab_library._validation import integer
from mab_library.policies.base import Policy, _random_argmax


class RandomPolicy(Policy):
    def select(self, rng):
        return int(rng.integers(self.n_arms))


class ExploreThenCommit(Policy):
    def __init__(self, n_arms, exploration_pulls=10):
        super().__init__(n_arms)
        self.exploration_pulls = integer(
            exploration_pulls, "exploration_pulls", minimum=1
        )
        self.committed_arm = None

    def select(self, rng):
        if self.stats.n_observations < self.n_arms * self.exploration_pulls:
            return self.stats.n_observations % self.n_arms
        if self.committed_arm is None:
            self.committed_arm = _random_argmax(self.stats.means, rng)
        return self.committed_arm

    def reset(self):
        super().reset()
        self.committed_arm = None


__all__ = ["RandomPolicy", "ExploreThenCommit"]
