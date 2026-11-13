"""Experiment 2 policies (paper Sec. 3 and Sec. 6).

All policies follow the runner API: `reset()`, `select_arm()`,
`update(arm, reward)`, and `get_state()`. Ties in an argmax are broken
uniformly at random with the policy's own RNG.
"""

from __future__ import annotations

from typing import Any

import numpy as np


def _argmax_random_tie(values: np.ndarray, rng: np.random.Generator) -> int:
    candidates = np.flatnonzero(values == np.max(values))
    return int(rng.choice(candidates))


def bernoulli_kl(p: np.ndarray | float, q: float) -> np.ndarray:
    """KL divergence `d(p, q)` between Bernoulli distributions, `0 log 0 = 0`.

    `q` must lie in the open interval (0, 1).
    """

    p = np.asarray(p, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        first = np.where(p > 0.0, p * np.log(p / q), 0.0)
        second = np.where(p < 1.0, (1.0 - p) * np.log((1.0 - p) / (1.0 - q)), 0.0)
    return first + second


class RS:
    """Risk-sensitive Satisficing with a fixed satisfaction level `S`.

    Value `I_i = rho_i (r_bar_i - S)` with `rho_i = n_i / N` (paper eq:rs) and
    greedy selection (paper eq:rs_action_selection). Sample means start at
    `initial_action_value` and counts at `initial_trial_count` so that `rho_i`
    is defined at the first step (paper Sec. 6.1).
    """

    def __init__(
        self,
        num_arms: int,
        *,
        satisfaction_level: float,
        initial_action_value: float = 0.5,
        initial_trial_count: float = 1e-4,
        seed: int | None = None,
    ):
        self.num_arms = int(num_arms)
        self.satisfaction_level = float(satisfaction_level)
        self.initial_action_value = float(initial_action_value)
        self.initial_trial_count = float(initial_trial_count)
        self._seed = seed
        self.reset()

    def reset(self) -> None:
        self._rng = np.random.default_rng(self._seed)
        self.action_values = np.full(self.num_arms, self.initial_action_value, dtype=float)
        self.action_counts = np.full(self.num_arms, self.initial_trial_count, dtype=float)
        self._selected_arm: int | None = None
        self._used_satisfaction_level = self.satisfaction_level

    def _satisfaction_level_for_selection(self) -> float:
        return self.satisfaction_level

    def rs_values(self, satisfaction_level: float) -> np.ndarray:
        rho = self.action_counts / np.sum(self.action_counts)
        return rho * (self.action_values - satisfaction_level)

    def select_arm(self) -> int:
        self._used_satisfaction_level = self._satisfaction_level_for_selection()
        self._selected_arm = _argmax_random_tie(self.rs_values(self._used_satisfaction_level), self._rng)
        return self._selected_arm

    def update(self, arm: int, reward: int) -> None:
        step_size = 1.0 / (1.0 + self.action_counts[arm])
        self.action_values[arm] += step_size * (float(reward) - self.action_values[arm])
        self.action_counts[arm] += 1.0
        self._selected_arm = int(arm)

    def get_state(self) -> dict[str, Any]:
        return {
            "selected_arm": self._selected_arm,
            "action_values": self.action_values.copy(),
            "action_counts": self.action_counts.copy(),
            "satisfaction_level": self.satisfaction_level,
            "used_satisfaction_level": self._used_satisfaction_level,
        }


class RSWithDynamicSatisfactionLevel(RS):
    """RS + dynamic satisfaction-level strategy (paper Algorithm 1, Appendix B).

    `satisfaction_level` is the initial level `S_0`. Right before every
    selection the level `S'` is recomputed from the current counts and sample
    means:

    - `g = argmax_i r_bar_i`
    - `D_j = d(r_bar_j, r_bar_g)` and `tau_j = exp(-n_j D_j)` for `j != g`
    - `S_j = r_bar_g + tau_j / (1 - tau_j) (r_bar_g - r_bar_j)`
    - `S' = min(S_0, max_j S_j)`

    Algorithm 1 assumes a unique empirical best arm with `r_bar_g < S_0`.
    Outside that assumption the level is left at `S_0`.
    """

    def adjusted_satisfaction_level(self) -> float:
        initial_level = self.satisfaction_level
        values = self.action_values
        best_value = float(np.max(values))
        best_arms = np.flatnonzero(values == best_value)
        if best_arms.size != 1 or best_value >= initial_level:
            return initial_level

        others = np.arange(self.num_arms) != best_arms[0]
        divergences = bernoulli_kl(values[others], best_value)
        ratios = np.exp(-self.action_counts[others] * divergences)
        with np.errstate(divide="ignore"):
            pairwise_levels = best_value + ratios / (1.0 - ratios) * (best_value - values[others])
        return float(min(initial_level, np.max(pairwise_levels)))

    def _satisfaction_level_for_selection(self) -> float:
        return self.adjusted_satisfaction_level()


class SATUCBPlus:
    """SAT-UCB+ (Michel & Ortner, 2022), paper eq:sat_ucb_plus_action_selection.

    Each arm is pulled once. Afterwards, at step `t` (1-indexed),
    `f(t) = 1 + t log^2 t` and `beta_i = sqrt(2 log f(t) / n_i)`.
    If some arm satisfies `r_bar_i >= S`, the arm maximizing
    `(UCB_i - max(S, LCB_i)) / beta_i` among those arms is chosen; otherwise
    the arm with the largest `UCB_i` is chosen.
    """

    def __init__(self, num_arms: int, *, satisfaction_level: float, seed: int | None = None):
        self.num_arms = int(num_arms)
        self.satisfaction_level = float(satisfaction_level)
        self._seed = seed
        self.reset()

    def reset(self) -> None:
        self._rng = np.random.default_rng(self._seed)
        self.action_values = np.zeros(self.num_arms, dtype=float)
        self.action_counts = np.zeros(self.num_arms, dtype=float)
        self._selected_arm: int | None = None

    def confidence_width(self) -> np.ndarray:
        step = float(np.sum(self.action_counts)) + 1.0
        log_f = np.log(1.0 + step * np.log(step) ** 2)
        return np.sqrt(2.0 * log_f / self.action_counts)

    def select_arm(self) -> int:
        untried = np.flatnonzero(self.action_counts == 0.0)
        if untried.size > 0:
            self._selected_arm = int(untried[0])
            return self._selected_arm

        width = self.confidence_width()
        ucb = self.action_values + width
        satisfied = self.action_values >= self.satisfaction_level
        if np.any(satisfied):
            lcb = self.action_values - width
            index = (ucb - np.maximum(self.satisfaction_level, lcb)) / width
            index = np.where(satisfied, index, -np.inf)
            self._selected_arm = _argmax_random_tie(index, self._rng)
        else:
            self._selected_arm = _argmax_random_tie(ucb, self._rng)
        return self._selected_arm

    def update(self, arm: int, reward: int) -> None:
        self.action_counts[arm] += 1.0
        self.action_values[arm] += (float(reward) - self.action_values[arm]) / self.action_counts[arm]
        self._selected_arm = int(arm)

    def get_state(self) -> dict[str, Any]:
        return {
            "selected_arm": self._selected_arm,
            "action_values": self.action_values.copy(),
            "action_counts": self.action_counts.copy(),
            "satisfaction_level": self.satisfaction_level,
        }


class SoftSatisficing:
    """Softsatisficing (Kamiya & Takahashi, 2022), paper eq:softsatisficing.

    `P(i) ∝ exp(E_i)` with `E_i = -log(S - r_bar_i)`, i.e. `P(i) ∝ 1 / (S - r_bar_i)`.
    If some arm already satisfies `r_bar_i >= S`, `E_i` is undefined; the
    policy then chooses uniformly among the satisfied arms.
    """

    def __init__(
        self,
        num_arms: int,
        *,
        satisfaction_level: float,
        initial_action_value: float = 0.5,
        initial_trial_count: float = 1e-4,
        seed: int | None = None,
    ):
        self.num_arms = int(num_arms)
        self.satisfaction_level = float(satisfaction_level)
        self.initial_action_value = float(initial_action_value)
        self.initial_trial_count = float(initial_trial_count)
        self._seed = seed
        self.reset()

    def reset(self) -> None:
        self._rng = np.random.default_rng(self._seed)
        self.action_values = np.full(self.num_arms, self.initial_action_value, dtype=float)
        self.action_counts = np.full(self.num_arms, self.initial_trial_count, dtype=float)
        self._selected_arm: int | None = None

    def action_probabilities(self) -> np.ndarray:
        gap = self.satisfaction_level - self.action_values
        satisfied = gap <= 0.0
        if np.any(satisfied):
            return satisfied / float(np.sum(satisfied))
        weights = 1.0 / gap
        return weights / np.sum(weights)

    def select_arm(self) -> int:
        self._selected_arm = int(self._rng.choice(self.num_arms, p=self.action_probabilities()))
        return self._selected_arm

    def update(self, arm: int, reward: int) -> None:
        step_size = 1.0 / (1.0 + self.action_counts[arm])
        self.action_values[arm] += step_size * (float(reward) - self.action_values[arm])
        self.action_counts[arm] += 1.0
        self._selected_arm = int(arm)

    def get_state(self) -> dict[str, Any]:
        return {
            "selected_arm": self._selected_arm,
            "action_values": self.action_values.copy(),
            "action_counts": self.action_counts.copy(),
            "action_probabilities": self.action_probabilities(),
            "satisfaction_level": self.satisfaction_level,
        }


class TS:
    """Thompson Sampling with a `Beta(1, 1)` prior (paper Sec. 6.1)."""

    def __init__(self, num_arms: int, *, seed: int | None = None):
        self.num_arms = int(num_arms)
        self._seed = seed
        self.reset()

    def reset(self) -> None:
        self._rng = np.random.default_rng(self._seed)
        self.alpha = np.ones(self.num_arms, dtype=float)
        self.beta = np.ones(self.num_arms, dtype=float)
        self._selected_arm: int | None = None

    def select_arm(self) -> int:
        self._selected_arm = _argmax_random_tie(self._rng.beta(self.alpha, self.beta), self._rng)
        return self._selected_arm

    def update(self, arm: int, reward: int) -> None:
        if reward not in (0, 1):
            raise ValueError("reward must be binary for Thompson Sampling")
        self.alpha[arm] += reward
        self.beta[arm] += 1 - reward
        self._selected_arm = int(arm)

    def get_state(self) -> dict[str, Any]:
        return {
            "selected_arm": self._selected_arm,
            "action_values": self.alpha / (self.alpha + self.beta),
            "action_counts": self.alpha + self.beta - 2.0,
            "alpha": self.alpha.copy(),
            "beta": self.beta.copy(),
        }
