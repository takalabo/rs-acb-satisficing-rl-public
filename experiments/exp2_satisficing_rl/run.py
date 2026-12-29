"""Entry point for Experiment 2, regret over time (paper Sec. 6, Fig. 5).

Compares ten methods on 8-armed Bernoulli bandits whose reward probabilities
are drawn from `Uniform(0, 1)`, for two satisfaction levels: `S = S_opt` and
`S = 1.0`. The methods that adjust `S` start from `S_0 = S`; TS, IMED, UCB1,
and Opt-Greedy do not use `S`.

    PYTHONPATH=src python experiments/exp2_satisficing_rl/run.py --workers 8 --output-dir outputs/exp2
"""

from __future__ import annotations

from functools import partial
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
from rs_acb.metrics import optimal_satisfaction_level  # noqa: E402
from rs_acb.runner import default_checkpoints, final_regret_statistics, run_many  # noqa: E402
from rs_acb.stats import bootstrap_mean_ci  # noqa: E402
from rs_acb.table_io import write_table  # noqa: E402
from experiments.exp2_satisficing_rl.methods import (  # noqa: E402
    IMED,
    RS,
    OptimisticGreedy,
    RSAdaptiveAspiration,
    RSCaseBasedAspiration,
    RSWithDynamicSatisfactionLevel,
    SATUCBPlus,
    SoftSatisficing,
    TS,
    UCB1,
)

# Paper defaults (Sec. 6.1).
NUM_ARMS = 8
DEFAULT_NUM_RUNS = 1_000
DEFAULT_HORIZON = 150_000

# case key -> satisfaction level (None: S_opt of the simulation's bandit)
CASES: dict[str, float | None] = {"s_opt": None, "s_1_0": 1.0}

# method -> (policy class, uses a satisfaction level, policy seed offset)
METHODS: dict[str, tuple[type, bool, int]] = {
    "RS": (RS, True, 10_000_000),
    "RS (adjusted)": (RSWithDynamicSatisfactionLevel, True, 20_000_000),
    "SAT-UCB+": (SATUCBPlus, True, 30_000_000),
    "Softsatisficing": (SoftSatisficing, True, 40_000_000),
    "RS-AA": (RSAdaptiveAspiration, True, 90_000_000),
    "RS-CBA": (RSCaseBasedAspiration, True, 170_000_000),
    "TS": (TS, False, 50_000_000),
    "IMED": (IMED, False, 70_000_000),
    "UCB1": (UCB1, False, 60_000_000),
    "Opt-Greedy": (OptimisticGreedy, False, 140_000_000),
}


def probabilities_for_seed(run_seed: int) -> np.ndarray:
    """Reward probabilities of simulation `run_seed`."""

    return uniform_probabilities(NUM_ARMS, seed=run_seed)


def make_policy(run_seed: int, *, method: str, level: float | None):
    """Build the policy for one simulation (module-level so that it can be pickled)."""

    policy_class, uses_level, seed_offset = METHODS[method]
    seed = run_seed + seed_offset
    if not uses_level:
        return policy_class(NUM_ARMS, seed=seed)
    if level is None:
        level = optimal_satisfaction_level(probabilities_for_seed(run_seed))
    return policy_class(NUM_ARMS, satisfaction_level=level, seed=seed)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Experiment 2, Fig. 5 (paper Sec. 6).")
    parser.add_argument("--num-runs", type=int, default=DEFAULT_NUM_RUNS)
    parser.add_argument("--horizon", type=int, default=DEFAULT_HORIZON)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=1, help="number of worker processes")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--no-plot", action="store_true", help="write the data only; draw the figure later with plot.py")
    args = parser.parse_args(argv)

    steps = default_checkpoints(args.horizon)
    curves: dict[str, list] = {k: [] for k in ("case", "method", "step", "mean", "ci_low", "ci_high")}
    runs: dict[str, list] = {k: [] for k in ("case", "method", "run_seed", "final_regret")}
    summary: dict[str, list] = {k: [] for k in ("case", "method", "mean", "ci_low", "ci_high", "median")}
    for case, level in CASES.items():
        for method in METHODS:
            regret = run_many(
                partial(make_policy, method=method, level=level),
                probabilities_for_seed,
                num_runs=args.num_runs,
                horizon=args.horizon,
                seed=args.seed,
                checkpoints=steps,
                workers=args.workers,
            )
            ci_low, ci_high = bootstrap_mean_ci(regret)
            for name, values in (
                ("case", [case] * steps.size), ("method", [method] * steps.size), ("step", steps),
                ("mean", regret.mean(axis=0)), ("ci_low", ci_low), ("ci_high", ci_high),
            ):
                curves[name].extend(list(values))
            for name, values in (
                ("case", [case] * args.num_runs), ("method", [method] * args.num_runs),
                ("run_seed", range(args.seed, args.seed + args.num_runs)), ("final_regret", regret[:, -1]),
            ):
                runs[name].extend(list(values))
            statistics = final_regret_statistics(regret[:, -1])
            for name, value in {"case": case, "method": method, **statistics}.items():
                summary[name].append(value)
            print(f"{case}, {method}: final regret mean = {statistics['mean']:.1f}, median = {statistics['median']:.1f}")

    write_table(args.output_dir / "exp2_checkpoints.csv", curves)
    write_table(args.output_dir / "exp2_final_regret.csv", runs)
    write_table(args.output_dir / "exp2_summary.csv", summary)
    if not args.no_plot:
        from experiments.exp2_satisficing_rl.plot import plot_from_directory

        for path in plot_from_directory(args.output_dir, args.output_dir):
            print(f"saved {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
