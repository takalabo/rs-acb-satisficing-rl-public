"""Simulation runners shared by both experiments.

`run_single()` keeps a per-step trace for one trajectory. `run_many()` runs many
independent simulations and aggregates the requested traces online, so that
paper-scale runs (e.g. 1,000 simulations x 150,000 steps) fit in memory.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from typing import Any, Callable, Iterable, Protocol, Sequence

import numpy as np

from .bandit import BernoulliBandit, sample_bandit_probabilities
from .results import BatchResult, RunResult

CORE_HISTORY_KEYS = ("step", "selected_arm", "reward", "regret")


class PolicyLike(Protocol):
    def reset(self) -> None: ...

    def select_arm(self) -> int: ...

    def update(self, arm: int, reward: int) -> None: ...

    def get_state(self) -> dict[str, Any]: ...


def run_single(
    policy: PolicyLike,
    horizon: int,
    seed: int,
    *,
    probabilities: Sequence[float] | None = None,
    num_arms: int | None = None,
    config: dict[str, Any] | None = None,
    record: Iterable[str] | None = None,
) -> RunResult:
    """Run one simulation trajectory and return its result.

    `record` selects which history keys to keep. The core keys
    (`step`, `selected_arm`, `reward`, `regret`) are always available; any other
    key is read from `policy.get_state()`. `None` records the core keys plus
    every key returned by `get_state()`.

    `history["regret"]` is the cumulative pseudo-regret
    `sum_t (E[r_1st] - E[r_chosen])` (paper eq:regret_definition).
    """

    if probabilities is None:
        if num_arms is None:
            raise ValueError("num_arms is required when probabilities are omitted")
        probabilities = sample_bandit_probabilities(num_arms=num_arms, seed=seed)
    probabilities = np.asarray(probabilities, dtype=float)

    bandit = BernoulliBandit(probabilities=probabilities, seed=seed)
    policy.reset()

    record_all_state = record is None
    record_keys = set(CORE_HISTORY_KEYS) if record is None else set(record)
    state_keys = None if record_all_state else sorted(record_keys - set(CORE_HISTORY_KEYS))
    needs_state = record_all_state or bool(state_keys)

    selected = np.empty(horizon, dtype=np.int64)
    rewards = np.empty(horizon, dtype=np.int64)
    state_history: dict[str, list[Any]] = {}

    for step in range(horizon):
        arm = policy.select_arm()
        reward = bandit.pull(arm)
        policy.update(arm, reward)
        selected[step] = arm
        rewards[step] = reward

        if needs_state:
            state = policy.get_state()
            keys = state.keys() if record_all_state else state_keys
            for key in keys:
                state_history.setdefault(key, []).append(state.get(key))

    step_regret = bandit.best_probability - probabilities[selected]
    cumulative_regret = np.cumsum(step_regret)

    history: dict[str, Any] = {}
    core = {
        "step": np.arange(1, horizon + 1),
        "selected_arm": selected,
        "reward": rewards,
        "regret": cumulative_regret,
    }
    for key, values in core.items():
        if key in record_keys:
            history[key] = values
    history.update(state_history)

    summary = {
        "final_regret": float(cumulative_regret[-1]) if horizon > 0 else 0.0,
    }
    return RunResult(seed=seed, config=config or {}, history=history, summary=summary)


def _numeric_or_none(values: Any) -> np.ndarray | None:
    try:
        array = np.asarray(values, dtype=float)
    except (TypeError, ValueError):
        return None
    return array if array.size > 0 else None


def _run_indexed(
    run_seed: int,
    policy_factory: Callable[[int], PolicyLike],
    probabilities_factory: Callable[[int], np.ndarray] | None,
    horizon: int,
    num_arms: int | None,
    config: dict[str, Any] | None,
    record: tuple[str, ...],
) -> RunResult:
    probabilities = None if probabilities_factory is None else probabilities_factory(run_seed)
    return run_single(
        policy_factory(run_seed),
        horizon,
        run_seed,
        probabilities=probabilities,
        num_arms=num_arms,
        config=config,
        record=record,
    )


def run_many(
    policy_factory: Callable[[int], PolicyLike],
    num_runs: int,
    horizon: int,
    seed: int,
    *,
    probabilities_factory: Callable[[int], np.ndarray] | None = None,
    num_arms: int | None = None,
    config: dict[str, Any] | None = None,
    record: Sequence[str] = ("regret",),
    keep_results: bool = False,
    workers: int = 1,
) -> BatchResult:
    """Run `num_runs` simulations and average the recorded traces.

    Simulation `i` uses seed `seed + i` for both the bandit instance and (via
    the factories) the policy, so results do not depend on `workers`.

    With `workers > 1`, `policy_factory` and `probabilities_factory` must be
    picklable (module-level functions or `functools.partial` objects).
    """

    record = tuple(record)
    run_seeds = [seed + run_index for run_index in range(num_runs)]
    sums: dict[str, np.ndarray] = {}
    final_regrets = np.empty(num_runs, dtype=float)
    results: list[RunResult] = []

    def consume(index: int, result: RunResult) -> None:
        final_regrets[index] = result.summary["final_regret"]
        for key in record:
            values = _numeric_or_none(result.history.get(key))
            if values is None:
                continue
            if key in sums:
                sums[key] += values
            else:
                sums[key] = values.copy()
        if keep_results:
            results.append(result)

    args = (policy_factory, probabilities_factory, horizon, num_arms, config, record)
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(_run_indexed, run_seed, *args) for run_seed in run_seeds]
            for index, future in enumerate(futures):
                consume(index, future.result())
    else:
        for index, run_seed in enumerate(run_seeds):
            consume(index, _run_indexed(run_seed, *args))

    history = {key: total / num_runs for key, total in sums.items()}
    summary = {
        "batch_num_runs": num_runs,
        "batch_method_name": config.get("method", {}).get("name") if config else None,
        "batch_experiment_name": config.get("experiment", {}).get("name") if config else None,
        "batch_seed": seed,
        "final_regret_mean": float(np.mean(final_regrets)) if num_runs else None,
        "final_regret_std": float(np.std(final_regrets)) if num_runs else None,
    }
    return BatchResult(results=results, history=history, summary=summary)
