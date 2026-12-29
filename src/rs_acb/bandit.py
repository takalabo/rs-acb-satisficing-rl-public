"""Bandit environments used by both experiments."""

from __future__ import annotations

import numpy as np


class BernoulliBandit:
    """Bernoulli bandit with an explicit random generator."""

    def __init__(self, probabilities: np.ndarray, seed: int | None = None):
        probabilities = np.asarray(probabilities, dtype=float)
        if probabilities.ndim != 1:
            raise ValueError("probabilities must be a 1D array")
        if np.any(probabilities < 0.0) or np.any(probabilities > 1.0):
            raise ValueError("probabilities must be within [0, 1]")
        self.probabilities = probabilities
        self._rng = np.random.default_rng(seed)

    @property
    def num_arms(self) -> int:
        return int(self.probabilities.size)

    @property
    def best_probability(self) -> float:
        return float(np.max(self.probabilities))

    def pull(self, arm: int) -> int:
        if arm < 0 or arm >= self.num_arms:
            raise IndexError(f"arm index out of range: {arm}")
        return int(self._rng.random() < self.probabilities[arm])


def uniform_probabilities(num_arms: int, seed: int | None = None) -> np.ndarray:
    """Reward probabilities drawn from Uniform(0, 1)."""

    return np.random.default_rng(seed).random(num_arms)


def evenly_spaced_probabilities(num_arms: int) -> np.ndarray:
    """Reward probabilities `i / (K + 1)`, `i = 1, ..., K`."""

    return np.arange(1, num_arms + 1) / (num_arms + 1)
