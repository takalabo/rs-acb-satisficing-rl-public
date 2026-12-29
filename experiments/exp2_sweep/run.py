"""Experiment 2, satisfaction level x number of arms (paper Sec. 6, Fig. 6).

Final regret of seven methods for `K` in {2, 4, 8, 16} evenly spaced arms
(reward probabilities `i / (K + 1)`) and `S` = 0, 0.1, ..., 1. The gap between
neighboring arms, `1 / (K + 1)`, shrinks as `K` grows. The methods that adjust
`S` start from `S_0 = S`; TS and UCB1 do not use `S` and run once per `K`.

    PYTHONPATH=src python experiments/exp2_sweep/run.py --workers 8 --output-dir outputs/exp2_sweep
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Sequence
import argparse
import math
import sys

import numpy as np

if __package__ is None or __package__ == "":
    repo_root = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(repo_root))
    sys.path.insert(0, str(repo_root / "src"))

from rs_acb.bandit import evenly_spaced_probabilities  # noqa: E402
from rs_acb.runner import final_regret_statistics, simulate_regret  # noqa: E402
from rs_acb.table_io import write_table  # noqa: E402
from experiments.exp2_satisficing_rl.methods import (  # noqa: E402
    RS,
    RSAdaptiveAspiration,
    RSCaseBasedAspiration,
    RSWithDynamicSatisfactionLevel,
    SATUCBPlus,
    TS,
    UCB1,
)

DEFAULT_NUM_RUNS = 200
DEFAULT_HORIZON = 20_000
NUM_ARMS = (2, 4, 8, 16)
LEVELS = tuple(round(0.1 * i, 1) for i in range(11))

# method -> (policy class, uses a satisfaction level, policy seed offset)
METHODS: dict[str, tuple[type, bool, int]] = {
    "RS": (RS, True, 1_000_000),
    "RS (adjusted)": (RSWithDynamicSatisfactionLevel, True, 2_000_000),
    "SAT-UCB+": (SATUCBPlus, True, 3_000_000),
    "RS-AA": (RSAdaptiveAspiration, True, 9_000_000),
    "RS-CBA": (RSCaseBasedAspiration, True, 25_000_000),
    "TS": (TS, False, 6_000_000),
    "UCB1": (UCB1, False, 7_000_000),
}


def _simulate(task: tuple[int, str, float, int, int]) -> float:
    """Final regret of one simulation."""

    num_arms, method, level, run_seed, horizon = task
    policy_class, uses_level, seed_offset = METHODS[method]
    kwargs = {"satisfaction_level": level} if uses_level else {}
    policy = policy_class(num_arms, seed=run_seed + seed_offset, **kwargs)
    return float(simulate_regret(policy, evenly_spaced_probabilities(num_arms), horizon=horizon, seed=run_seed)[-1])


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Experiment 2, Fig. 6 (paper Sec. 6).")
    parser.add_argument("--num-runs", type=int, default=DEFAULT_NUM_RUNS)
    parser.add_argument("--horizon", type=int, default=DEFAULT_HORIZON)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=1, help="number of worker processes")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--no-plot", action="store_true", help="write the data only; draw the figure later with plot.py")
    args = parser.parse_args(argv)

    # Methods without S have the level NaN (an empty cell in the CSV files).
    configs = [
        (num_arms, method, level)
        for num_arms in NUM_ARMS
        for method, (_, uses_level, _) in METHODS.items()
        for level in (LEVELS if uses_level else (math.nan,))
    ]
    tasks = [(*config, args.seed + i, args.horizon) for config in configs for i in range(args.num_runs)]
    if args.workers > 1:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            outputs = list(pool.map(_simulate, tasks, chunksize=max(1, len(tasks) // (args.workers * 20))))
    else:
        outputs = [_simulate(task) for task in tasks]

    runs: dict[str, list] = {k: [] for k in ("num_arms", "method", "S", "run_seed", "final_regret")}
    summary: dict[str, list] = {k: [] for k in ("num_arms", "method", "S", "mean", "ci_low", "ci_high", "median")}
    for index, (num_arms, method, level) in enumerate(configs):
        regret = np.asarray(outputs[index * args.num_runs:(index + 1) * args.num_runs])
        row = {"num_arms": num_arms, "method": method, "S": level, **final_regret_statistics(regret)}
        for name, value in row.items():
            summary[name].append(value)
        for name, values in (
            ("num_arms", [num_arms] * args.num_runs), ("method", [method] * args.num_runs),
            ("S", [level] * args.num_runs), ("run_seed", range(args.seed, args.seed + args.num_runs)),
            ("final_regret", regret),
        ):
            runs[name].extend(list(values))
    write_table(args.output_dir / "sweep_runs.csv", runs)
    write_table(args.output_dir / "sweep_summary.csv", summary)
    print(f"saved {args.output_dir / 'sweep_summary.csv'}")
    if not args.no_plot:
        from experiments.exp2_sweep.plot import plot_from_directory

        for path in plot_from_directory(args.output_dir, args.output_dir):
            print(f"saved {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
