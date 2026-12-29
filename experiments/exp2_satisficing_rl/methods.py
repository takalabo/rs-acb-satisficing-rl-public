"""Experiment 2 policies (paper Sec. 3 and Sec. 6).

All policies follow the runner API: `reset()`, `select_arm()`,
and `update(arm, reward)`. Ties in an argmax are broken
uniformly at random with the policy's own RNG.
"""

from __future__ import annotations

import math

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

    def _satisfaction_level_for_selection(self) -> float:
        return self.satisfaction_level

    def rs_values(self, satisfaction_level: float) -> np.ndarray:
        rho = self.action_counts / np.sum(self.action_counts)
        return rho * (self.action_values - satisfaction_level)

    def select_arm(self) -> int:
        return _argmax_random_tie(self.rs_values(self._satisfaction_level_for_selection()), self._rng)

    def update(self, arm: int, reward: int) -> None:
        step_size = 1.0 / (1.0 + self.action_counts[arm])
        self.action_values[arm] += step_size * (float(reward) - self.action_values[arm])
        self.action_counts[arm] += 1.0


class RSWithDynamicSatisfactionLevel(RS):
    """Dynamically adjusted RS (paper Algorithm 1, Appendix B).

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
        with np.errstate(divide="ignore", invalid="ignore"):
            pairwise_levels = best_value + ratios / (1.0 - ratios) * (best_value - values[others])
        return float(min(initial_level, np.max(pairwise_levels)))

    def _satisfaction_level_for_selection(self) -> float:
        return self.adjusted_satisfaction_level()


class RSAdaptiveAspiration(RS):
    """RS with adaptive aspiration (RS-AA), paper eq:rs_aa.

    The satisfaction level follows the aspiration update of Karandikar et al.
    (1998): after every step,

        S_{t+1} = lambda S_t + (1 - lambda) r_t,   S_1 = S_0,

    where `S_0` is `satisfaction_level` and `lambda_` is the fraction of the
    previous level that is kept. RS selection (paper eq:rs) uses the current
    `S_t`.
    """

    def __init__(self, num_arms: int, *, satisfaction_level: float, lambda_: float = 0.999, **kwargs):
        if not 0.0 < lambda_ < 1.0:
            raise ValueError("lambda_ must be in (0, 1)")
        self.lambda_ = float(lambda_)
        super().__init__(num_arms, satisfaction_level=satisfaction_level, **kwargs)

    def reset(self) -> None:
        super().reset()
        self.current_level = self.satisfaction_level

    def _satisfaction_level_for_selection(self) -> float:
        return self.current_level

    def update(self, arm: int, reward: int) -> None:
        super().update(arm, reward)
        self.current_level = self.lambda_ * self.current_level + (1.0 - self.lambda_) * float(reward)


class RSCaseBasedAspiration(RS):
    """RS with case-based aspiration (RS-CBA), paper eq:rs_cba.

    The satisfaction level follows Gilboa & Schmeidler (1996). After step `t`,

        S_{t+1} = kappa S_t + (1 - kappa) max_{i tried} r_bar_i,   S_1 = S_0

    (realistic update), where the maximum runs over the arms selected so far
    and `S_0` is `satisfaction_level`. At the predetermined raising times the
    level is set to `max_{i tried} r_bar_i + h` instead (ambitious update).
    The paper raises it at `t = 4^l`, `l = 0, 1, 2, ...` (`"powers_of_4"`);
    `"squares"` (`t = l^2`) is used only in the preliminary experiment of
    Sec. 6.3. RS selection (paper eq:rs) uses the current `S_t`.
    """

    RAISING_TIMES = ("powers_of_4", "squares")

    def __init__(
        self,
        num_arms: int,
        *,
        satisfaction_level: float,
        kappa: float = 0.9,
        h: float = 0.01,
        raising_times: str = "powers_of_4",
        **kwargs,
    ):
        if not 0.0 < kappa < 1.0:
            raise ValueError("kappa must be in (0, 1)")
        if h <= 0.0:
            raise ValueError("h must be positive")
        if raising_times not in self.RAISING_TIMES:
            raise ValueError(f"raising_times must be one of {self.RAISING_TIMES}")
        self.kappa = float(kappa)
        self.h = float(h)
        self.raising_times = raising_times
        super().__init__(num_arms, satisfaction_level=satisfaction_level, **kwargs)

    def reset(self) -> None:
        super().reset()
        self.current_level = self.satisfaction_level
        self._step = 0

    def _satisfaction_level_for_selection(self) -> float:
        return self.current_level

    def _is_raising_time(self, t: int) -> bool:
        if self.raising_times == "powers_of_4":
            return t & (t - 1) == 0 and (t.bit_length() - 1) % 2 == 0
        return math.isqrt(t) ** 2 == t

    def update(self, arm: int, reward: int) -> None:
        super().update(arm, reward)
        self._step += 1
        best_mean = float(np.max(self.action_values[self.action_counts >= 1.0]))
        if self._is_raising_time(self._step):
            self.current_level = best_mean + self.h
        else:
            self.current_level = self.kappa * self.current_level + (1.0 - self.kappa) * best_mean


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

    def confidence_width(self) -> np.ndarray:
        step = float(np.sum(self.action_counts)) + 1.0
        log_f = np.log(1.0 + step * np.log(step) ** 2)
        return np.sqrt(2.0 * log_f / self.action_counts)

    def select_arm(self) -> int:
        untried = np.flatnonzero(self.action_counts == 0.0)
        if untried.size > 0:
            return int(untried[0])

        width = self.confidence_width()
        ucb = self.action_values + width
        satisfied = self.action_values >= self.satisfaction_level
        if np.any(satisfied):
            lcb = self.action_values - width
            index = (ucb - np.maximum(self.satisfaction_level, lcb)) / width
            index = np.where(satisfied, index, -np.inf)
            return _argmax_random_tie(index, self._rng)
        return _argmax_random_tie(ucb, self._rng)

    def update(self, arm: int, reward: int) -> None:
        self.action_counts[arm] += 1.0
        self.action_values[arm] += (float(reward) - self.action_values[arm]) / self.action_counts[arm]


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

    def action_probabilities(self) -> np.ndarray:
        gap = self.satisfaction_level - self.action_values
        satisfied = gap <= 0.0
        if np.any(satisfied):
            return satisfied / float(np.sum(satisfied))
        weights = 1.0 / gap
        return weights / np.sum(weights)

    def select_arm(self) -> int:
        return int(self._rng.choice(self.num_arms, p=self.action_probabilities()))

    def update(self, arm: int, reward: int) -> None:
        step_size = 1.0 / (1.0 + self.action_counts[arm])
        self.action_values[arm] += step_size * (float(reward) - self.action_values[arm])
        self.action_counts[arm] += 1.0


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

    def select_arm(self) -> int:
        return _argmax_random_tie(self._rng.beta(self.alpha, self.beta), self._rng)

    def update(self, arm: int, reward: int) -> None:
        if reward not in (0, 1):
            raise ValueError("reward must be binary for Thompson Sampling")
        self.alpha[arm] += reward
        self.beta[arm] += 1 - reward


class _EmpiricalMeanPolicy:
    """Shared state for index policies that start by pulling each arm once."""

    def __init__(self, num_arms: int, *, seed: int | None = None):
        self.num_arms = int(num_arms)
        self._seed = seed
        self.reset()

    def reset(self) -> None:
        self._rng = np.random.default_rng(self._seed)
        self.action_values = np.zeros(self.num_arms, dtype=float)
        self.action_counts = np.zeros(self.num_arms, dtype=float)

    def _index_choice(self) -> int:
        raise NotImplementedError

    def select_arm(self) -> int:
        untried = np.flatnonzero(self.action_counts == 0.0)
        if untried.size > 0:
            return int(untried[0])
        return self._index_choice()

    def update(self, arm: int, reward: int) -> None:
        self.action_counts[arm] += 1.0
        self.action_values[arm] += (float(reward) - self.action_values[arm]) / self.action_counts[arm]


class UCB1(_EmpiricalMeanPolicy):
    """UCB1 (Auer et al., 2002): `argmax_i r_bar_i + sqrt(2 log t / n_i)`.

    Each arm is pulled once first; `t` is the number of completed steps.
    """

    def _index_choice(self) -> int:
        step = float(np.sum(self.action_counts))
        index = self.action_values + np.sqrt(2.0 * np.log(step) / self.action_counts)
        return _argmax_random_tie(index, self._rng)


class IMED(_EmpiricalMeanPolicy):
    """IMED (Honda & Takemura, 2015) for Bernoulli rewards.

    Index `I_i = n_i d(r_bar_i, r_bar_max) + log n_i`; the arm with the smallest
    index is chosen. Each arm is pulled once first. The second KL argument is
    clipped to `[1e-12, 1 - 1e-12]` so that the divergence stays finite.
    """

    _EPS = 1e-12

    def _index_choice(self) -> int:
        best = float(np.clip(np.max(self.action_values), self._EPS, 1.0 - self._EPS))
        index = self.action_counts * bernoulli_kl(self.action_values, best) + np.log(self.action_counts)
        return _argmax_random_tie(-index, self._rng)


class OptimisticGreedy:
    """Greedy selection with optimistic initialization (Opt-Greedy), paper Sec. 6.

    Every arm starts from the prior `Beta(alpha_0, 1)`; the policy selects the
    arm with the largest posterior mean `(alpha_0 + successes) / (alpha_0 + 1 + n_i)`.
    """

    def __init__(self, num_arms: int, *, alpha0: float = 99.0, seed: int | None = None):
        self.num_arms = int(num_arms)
        self.alpha0 = float(alpha0)
        self._seed = seed
        self.reset()

    def reset(self) -> None:
        self._rng = np.random.default_rng(self._seed)
        self.successes = np.zeros(self.num_arms, dtype=float)
        self.action_counts = np.zeros(self.num_arms, dtype=float)

    def estimates(self) -> np.ndarray:
        return (self.alpha0 + self.successes) / (self.alpha0 + 1.0 + self.action_counts)

    def select_arm(self) -> int:
        return _argmax_random_tie(self.estimates(), self._rng)

    def update(self, arm: int, reward: int) -> None:
        self.successes[arm] += float(reward)
        self.action_counts[arm] += 1.0
