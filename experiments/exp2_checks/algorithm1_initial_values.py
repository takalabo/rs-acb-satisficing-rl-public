"""Initial values of the dynamically adjusted RS (paper Appendix B).

Changes the initial trial count (`1e-6`, `1e-2`, `1`; default `1e-4`) or the
initial sample mean (`0`, `1`; default `0.5`) of every arm, one at a time.
`K` = 8 and 16 arms with reward probabilities from `Uniform(0, 1)`,
200 simulations, 20,000 steps. The initial satisfaction level `S_0` is set
relative to the best and second-best reward probabilities `E_1` and `E_2` of
each simulation:

- `below_second`: `E_2 - (E_1 - E_2) / 2` (at least 0),
- `lower`, `s_opt`, `upper`: `E_2 + c (E_1 - E_2)` with `c` = 0.25, 0.5, 0.75,
- `above_best`: `E_1 + (1 - E_1) / 2`,
- `one`: 1.

All settings share the same random seeds (paired comparison).

    PYTHONPATH=src python experiments/exp2_checks/algorithm1_initial_values.py \\
        --workers 8 --output-dir outputs/exp2_checks
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Sequence
import argparse
import sys

import numpy as np

if __package__ is None or __package__ == "":
    repo_root = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(repo_root))
    sys.path.insert(0, str(repo_root / "src"))

from rs_acb.bandit import uniform_probabilities  # noqa: E402
from rs_acb.runner import final_regret_statistics, simulate_regret  # noqa: E402
from rs_acb.table_io import write_table  # noqa: E402
from experiments.exp2_satisficing_rl.methods import RSWithDynamicSatisfactionLevel  # noqa: E402

DEFAULT_NUM_RUNS = 200
DEFAULT_HORIZON = 20_000
NUM_ARMS = (8, 16)
POLICY_SEED_OFFSET = 2_000_000

SETTINGS: dict[str, dict[str, float]] = {
    "default": {},
    "count=1e-6": {"initial_trial_count": 1e-6},
    "count=1e-2": {"initial_trial_count": 1e-2},
    "count=1": {"initial_trial_count": 1.0},
    "mean=0": {"initial_action_value": 0.0},
    "mean=1": {"initial_action_value": 1.0},
}
LEVELS = ("below_second", "lower", "s_opt", "upper", "above_best", "one")


def initial_level(probabilities: np.ndarray, level: str) -> float:
    second, best = np.sort(probabilities)[-2:]
    gap = best - second
    return float({
        "below_second": max(0.0, second - gap / 2.0),
        "lower": second + 0.25 * gap,
        "s_opt": second + 0.5 * gap,
        "upper": second + 0.75 * gap,
        "above_best": best + (1.0 - best) / 2.0,
        "one": 1.0,
    }[level])


def _simulate(task: tuple[int, str, str, int, int]) -> float:
    num_arms, level, setting, run_seed, horizon = task
    probabilities = uniform_probabilities(num_arms, seed=run_seed)
    policy = RSWithDynamicSatisfactionLevel(
        num_arms, satisfaction_level=initial_level(probabilities, level), seed=run_seed + POLICY_SEED_OFFSET,
        **SETTINGS[setting],
    )
    return float(simulate_regret(policy, probabilities, horizon=horizon, seed=run_seed)[-1])


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Initial values of the dynamically adjusted RS (paper Appendix B).")
    parser.add_argument("--num-runs", type=int, default=DEFAULT_NUM_RUNS)
    parser.add_argument("--horizon", type=int, default=DEFAULT_HORIZON)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=1, help="number of worker processes")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)

    configs = [(k, level, setting) for k in NUM_ARMS for level in LEVELS for setting in SETTINGS]
    tasks = [(*config, args.seed + i, args.horizon) for config in configs for i in range(args.num_runs)]
    if args.workers > 1:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            outputs = list(pool.map(_simulate, tasks, chunksize=max(1, len(tasks) // (args.workers * 20))))
    else:
        outputs = [_simulate(task) for task in tasks]

    names = ("num_arms", "level", "setting", "mean", "ci_low", "ci_high", "median")
    table: dict[str, list] = {name: [] for name in names}
    for index, (num_arms, level, setting) in enumerate(configs):
        stats = final_regret_statistics(outputs[index * args.num_runs:(index + 1) * args.num_runs])
        for name, value in {"num_arms": num_arms, "level": level, "setting": setting, **stats}.items():
            table[name].append(value)
        print(
            f"K = {num_arms}, {level}, {setting}: final regret = {stats['mean']:.1f} "
            f"(95% CI {stats['ci_low']:.1f}-{stats['ci_high']:.1f})"
        )
    print(f"saved {write_table(args.output_dir / 'algorithm1_initial_values.csv', table)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
