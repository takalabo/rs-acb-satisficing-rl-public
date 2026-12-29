"""Simulation runner and regret statistics of Experiment 2.

Simulation `i` uses seed `seed + i` for its rewards (and, through the
factories, for its bandit instance and policy), so the results do not depend
on the number of worker processes.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from functools import partial
from typing import Any, Callable, Protocol, Sequence

import numpy as np

from .bandit import BernoulliBandit
from .stats import bootstrap_mean_ci

DEFAULT_NUM_CHECKPOINTS = 200


class PolicyLike(Protocol):
    def reset(self) -> None: ...

    def select_arm(self) -> int: ...

    def update(self, arm: int, reward: int) -> None: ...


def default_checkpoints(horizon: int, num: int = DEFAULT_NUM_CHECKPOINTS) -> np.ndarray:
    """Evenly spaced 1-indexed steps, always including `horizon`."""

    return np.unique(np.linspace(1, horizon, num=min(num, horizon)).round().astype(np.int64))


def simulate_regret(policy: PolicyLike, probabilities: Sequence[float], *, horizon: int, seed: int) -> np.ndarray:
    """Cumulative regret `sum_t (E[r_1st] - E[r_chosen])` at every step (paper eq:regret_definition)."""

    probabilities = np.asarray(probabilities, dtype=float)
    bandit = BernoulliBandit(probabilities=probabilities, seed=seed)
    policy.reset()
    selected = np.empty(horizon, dtype=np.int64)
    for step in range(horizon):
        arm = policy.select_arm()
        policy.update(arm, bandit.pull(arm))
        selected[step] = arm
    return np.cumsum(bandit.best_probability - probabilities[selected])


def _regret_at_checkpoints(
    run_seed: int,
    policy_factory: Callable[[int], PolicyLike],
    probabilities_factory: Callable[[int], np.ndarray],
    horizon: int,
    checkpoints: np.ndarray,
) -> np.ndarray:
    regret = simulate_regret(policy_factory(run_seed), probabilities_factory(run_seed), horizon=horizon, seed=run_seed)
    return regret[checkpoints - 1]


def run_many(
    policy_factory: Callable[[int], PolicyLike],
    probabilities_factory: Callable[[int], np.ndarray],
    *,
    num_runs: int,
    horizon: int,
    seed: int,
    checkpoints: Sequence[int],
    workers: int = 1,
) -> np.ndarray:
    """Cumulative regret of every simulation at `checkpoints` (1-indexed steps).

    Returns an array of shape `(num_runs, len(checkpoints))`. With
    `workers > 1` the factories must be picklable (module-level functions or
    `functools.partial` objects).
    """

    simulate = partial(
        _regret_at_checkpoints,
        policy_factory=policy_factory,
        probabilities_factory=probabilities_factory,
        horizon=horizon,
        checkpoints=np.asarray(checkpoints, dtype=np.int64),
    )
    run_seeds = [seed + index for index in range(num_runs)]
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            return np.stack(list(pool.map(simulate, run_seeds)))
    return np.stack([simulate(run_seed) for run_seed in run_seeds])


def final_regret_statistics(final_regrets: Sequence[float]) -> dict[str, Any]:
    """Mean, 95% bootstrap CI of the mean, and median of the final regret."""

    final_regrets = np.asarray(final_regrets, dtype=float)
    low, high = bootstrap_mean_ci(final_regrets)
    return {
        "mean": float(np.mean(final_regrets)),
        "ci_low": float(low),
        "ci_high": float(high),
        "median": float(np.median(final_regrets)),
    }
