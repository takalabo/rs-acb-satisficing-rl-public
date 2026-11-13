"""Bandit environments used by both experiments."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class BernoulliBanditConfig:
    """Configuration for a Bernoulli bandit instance."""

    probabilities: np.ndarray

    @property
    def num_arms(self) -> int:
        return int(self.probabilities.shape[0])


class BernoulliBandit:
    """Bernoulli bandit with an explicit random generator."""

    def __init__(self, probabilities: np.ndarray, seed: int | None = None):
        probabilities = np.asarray(probabilities, dtype=float)
        if probabilities.ndim != 1:
            raise ValueError("probabilities must be a 1D array")
        if np.any(probabilities < 0.0) or np.any(probabilities > 1.0):
            raise ValueError("probabilities must be within [0, 1]")
        self._config = BernoulliBanditConfig(probabilities=probabilities)
        self._rng = np.random.default_rng(seed)

    @property
    def probabilities(self) -> np.ndarray:
        return self._config.probabilities

    @property
    def num_arms(self) -> int:
        return self._config.num_arms

    @property
    def best_probability(self) -> float:
        return float(np.max(self.probabilities))

    def pull(self, arm: int) -> int:
        if arm < 0 or arm >= self.num_arms:
            raise IndexError(f"arm index out of range: {arm}")
        return int(self._rng.random() < self.probabilities[arm])


def sample_bandit_probabilities(
    num_arms: int,
    seed: int | None = None,
) -> np.ndarray:
    """Sample true reward probabilities from Uniform(0, 1)."""

    rng = np.random.default_rng(seed)
    return rng.random(num_arms)
