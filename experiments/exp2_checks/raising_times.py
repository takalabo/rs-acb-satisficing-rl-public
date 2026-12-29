"""Raising times of RS-CBA (preliminary experiment, paper Sec. 6.3).

Changes only the steps at which RS-CBA raises the satisfaction level, from
`t = 4^l` (used in the paper's experiments) to `t = l^2`, with the same
`kappa = 0.9` and `h = 0.01`. Eight evenly spaced arms, `S_0 = S_opt`,
100 simulations, 10,000 steps.

    PYTHONPATH=src python experiments/exp2_checks/raising_times.py
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence
import argparse
import sys

if __package__ is None or __package__ == "":
    repo_root = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(repo_root))
    sys.path.insert(0, str(repo_root / "src"))

from rs_acb.bandit import evenly_spaced_probabilities  # noqa: E402
from rs_acb.metrics import optimal_satisfaction_level  # noqa: E402
from rs_acb.runner import final_regret_statistics, simulate_regret  # noqa: E402
from experiments.exp2_satisficing_rl.methods import RSCaseBasedAspiration  # noqa: E402

NUM_ARMS = 8
DEFAULT_NUM_RUNS = 100
DEFAULT_HORIZON = 10_000
POLICY_SEED_OFFSET = 3


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Raising times of RS-CBA (paper Sec. 6.3).")
    parser.add_argument("--num-runs", type=int, default=DEFAULT_NUM_RUNS)
    parser.add_argument("--horizon", type=int, default=DEFAULT_HORIZON)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)

    probabilities = evenly_spaced_probabilities(NUM_ARMS)
    s_opt = optimal_satisfaction_level(probabilities)
    for raising_times in RSCaseBasedAspiration.RAISING_TIMES:
        final_regrets = []
        for run_seed in range(args.seed, args.seed + args.num_runs):
            policy = RSCaseBasedAspiration(
                NUM_ARMS, satisfaction_level=s_opt, raising_times=raising_times, seed=run_seed + POLICY_SEED_OFFSET
            )
            final_regrets.append(simulate_regret(policy, probabilities, horizon=args.horizon, seed=run_seed)[-1])
        stats = final_regret_statistics(final_regrets)
        print(f"{raising_times}: final regret = {stats['mean']:.1f} (95% CI {stats['ci_low']:.1f}-{stats['ci_high']:.1f})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
