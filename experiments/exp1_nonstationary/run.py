"""Experiment 1, multi-armed nonstationary task (paper Sec. 5, Fig. 4).

Compares ACB with the other models of Experiment 1 on an eight-armed
Bernoulli bandit with evenly spaced reward probabilities `i / (K + 1)`, in two
tasks that share everything except the change:

- `stationary`: the reward probabilities do not change for 40,000 steps.
- `shuffled`: they are shuffled at random once, at step 10,000; the optimal
  arm always moves to another arm.

Every simulation starts from a random assignment of the reward probabilities
to the arms. The first 80 steps select the eight arms in turn, 10 times each;
afterwards every model selects greedily on its own estimate. Simulation `i`
uses seed `seed + i` in both tasks, and every model faces the same schedule
and the same random numbers for the rewards.

ACB uses `S = S_opt`. The prior mean of Forgetful-Bayes and Standard-Bayes
(`alpha_0 + beta_0 = 4`) and `mu` and the initial value of FQL are also
`S_opt`, so that all models start from the same prior information. The other
parameters follow Experiment 1.

    PYTHONPATH=src python experiments/exp1_nonstationary/run.py --workers 8 --output-dir outputs/exp1_nonstationary
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Sequence
import argparse
import json
import sys

import numpy as np

if __package__ is None or __package__ == "":
    repo_root = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(repo_root))
    sys.path.insert(0, str(repo_root / "src"))

from rs_acb.bandit import evenly_spaced_probabilities  # noqa: E402
from rs_acb.metrics import optimal_satisfaction_level  # noqa: E402
from rs_acb.stats import bootstrap_mean_ci  # noqa: E402
from rs_acb.table_io import write_table  # noqa: E402
from experiments.exp1_bayesian_like.methods import ACB, FQL, ForgetfulBayes, StandardBayes  # noqa: E402
from experiments.exp1_bayesian_like.run import (  # noqa: E402
    DEFAULT_ALPHA0,
    DEFAULT_BETA0,
    DEFAULT_FQL_FORGETTING_RATE,
    DEFAULT_FQL_LEARNING_RATE,
    DEFAULT_GAMMA,
    DEFAULT_INITIAL_TRIAL_COUNT,
)

NUM_ARMS = 8
DEFAULT_NUM_RUNS = 200
DEFAULT_HORIZON = 40_000
DEFAULT_CHANGE_STEP = 10_000
FORCED_PULLS_PER_ARM = 10
PRIOR_STRENGTH = DEFAULT_ALPHA0 + DEFAULT_BETA0
CHECKPOINT = 100  # cumulative regret is kept every 100 steps
GROWTH_WINDOW = 10_000  # last steps checked for a further increase in regret
FINAL_WINDOW = 1_000  # last steps used for the share of the optimal arm

ENVIRONMENTS = ("stationary", "shuffled")
MODELS = ("Standard-Bayes", "Forgetful-Bayes", "Attention-competitive-Bayes", "FQL")


def make_agent(model: str):
    s_opt = optimal_satisfaction_level(evenly_spaced_probabilities(NUM_ARMS))
    prior = {"alpha0": s_opt * PRIOR_STRENGTH, "beta0": (1.0 - s_opt) * PRIOR_STRENGTH}
    if model == "Standard-Bayes":
        return StandardBayes(NUM_ARMS, **prior)
    if model == "Forgetful-Bayes":
        return ForgetfulBayes(NUM_ARMS, gamma=DEFAULT_GAMMA, **prior)
    if model == "Attention-competitive-Bayes":
        return ACB(
            NUM_ARMS, satisfaction_level=s_opt, initial_action_value=s_opt,
            initial_trial_count=DEFAULT_INITIAL_TRIAL_COUNT,
        )
    if model == "FQL":
        return FQL(
            NUM_ARMS, mu=s_opt, initial_action_value=s_opt, initial_trial_count=DEFAULT_INITIAL_TRIAL_COUNT,
            learning_rate=DEFAULT_FQL_LEARNING_RATE, forgetting_rate=DEFAULT_FQL_FORGETTING_RATE,
        )
    raise ValueError(f"unknown model: {model}")


def reward_probabilities(run_seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Reward probabilities before and after the shuffle; the optimal arm moves."""

    rng = np.random.default_rng([run_seed, 7])
    probabilities = evenly_spaced_probabilities(NUM_ARMS)
    before = rng.permutation(probabilities)
    while True:
        after = rng.permutation(probabilities)
        if np.argmax(after) != np.argmax(before):
            return before, after


def _simulate(task: tuple[str, str, int, int, int]) -> dict[str, Any]:
    """One simulation of a model in the stationary or the shuffled task."""

    model, environment, run_seed, horizon, change_step = task
    agent = make_agent(model)
    before, after = reward_probabilities(run_seed)
    uniforms = np.random.default_rng([run_seed, 11]).random(horizon)
    forced_steps = FORCED_PULLS_PER_ARM * NUM_ARMS

    step_regret = np.empty(horizon)
    final_optimal = 0
    for t in range(horizon):
        means = after if environment == "shuffled" and t >= change_step else before
        action = agent.select(t % NUM_ARMS if t < forced_steps else None)
        agent.update(action, int(uniforms[t] < means[action]))
        step_regret[t] = means.max() - means[action]
        if t >= horizon - FINAL_WINDOW:
            final_optimal += int(action == np.argmax(means))
    return {
        "regret": np.cumsum(step_regret)[CHECKPOINT - 1::CHECKPOINT],
        "final_optimal_share": final_optimal / min(FINAL_WINDOW, horizon),
    }


def last_increase_steps(regret: np.ndarray) -> np.ndarray:
    """Step of the last increase in regret per simulation, to the next multiple of `CHECKPOINT`."""

    return CHECKPOINT * (np.argmax(regret == regret[:, -1:], axis=1) + 1)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Multi-armed stationary and shuffled tasks, Fig. 4 (paper Sec. 5).")
    parser.add_argument("--num-runs", type=int, default=DEFAULT_NUM_RUNS)
    parser.add_argument("--horizon", type=int, default=DEFAULT_HORIZON)
    parser.add_argument("--change-step", type=int, default=DEFAULT_CHANGE_STEP)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--no-plot", action="store_true", help="write the data only; draw the figure later with plot.py")
    args = parser.parse_args(argv)
    if args.horizon % CHECKPOINT:
        parser.error(f"--horizon must be a multiple of {CHECKPOINT}")

    configs = [(model, environment) for model in MODELS for environment in ENVIRONMENTS]
    tasks = [
        (model, environment, args.seed + i, args.horizon, args.change_step)
        for model, environment in configs for i in range(args.num_runs)
    ]
    if args.workers > 1:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            outputs = list(pool.map(_simulate, tasks, chunksize=max(1, len(tasks) // (args.workers * 10))))
    else:
        outputs = [_simulate(task) for task in tasks]

    runs: dict[str, list] = {k: [] for k in ("model", "environment", "run_seed", "final_regret", "last_increase_step", "final_optimal_share")}
    curves: dict[str, list] = {k: [] for k in ("model", "environment", "step", "mean", "ci_low", "ci_high")}
    raw: dict[str, np.ndarray] = {}
    for index, (model, environment) in enumerate(configs):
        chunk = outputs[index * args.num_runs:(index + 1) * args.num_runs]
        regret = np.stack([o["regret"] for o in chunk])
        shares = [o["final_optimal_share"] for o in chunk]
        raw[f"{model}|{environment}"] = regret
        runs["model"].extend([model] * args.num_runs)
        runs["environment"].extend([environment] * args.num_runs)
        runs["run_seed"].extend(range(args.seed, args.seed + args.num_runs))
        runs["final_regret"].extend(list(regret[:, -1]))
        last_increase = last_increase_steps(regret)
        runs["last_increase_step"].extend(list(last_increase))
        runs["final_optimal_share"].extend(shares)
        ci_low, ci_high = bootstrap_mean_ci(regret)
        steps = CHECKPOINT * np.arange(1, regret.shape[1] + 1)
        curves["model"].extend([model] * steps.size)
        curves["environment"].extend([environment] * steps.size)
        curves["step"].extend(list(steps))
        curves["mean"].extend(list(regret.mean(axis=0)))
        curves["ci_low"].extend(list(ci_low))
        curves["ci_high"].extend(list(ci_high))
        growing = int(np.sum(last_increase > args.horizon - GROWTH_WINDOW))
        print(
            f"{model}, {environment}: final regret = {regret[:, -1].mean():.1f}\n"
            f"  last increase in regret, slowest simulation: step {last_increase.max()}\n"
            f"  regret increased in the last {GROWTH_WINDOW} steps: {growing} of {args.num_runs} simulations\n"
            f"  optimal arm in more than half of the last {FINAL_WINDOW} steps: "
            f"{sum(share > 0.5 for share in shares)} of {args.num_runs} simulations"
        )
    write_table(args.output_dir / "nonstationary_runs.csv", runs)
    write_table(args.output_dir / "nonstationary_curves.csv", curves)
    np.savez_compressed(args.output_dir / "nonstationary_regret.npz", **raw)
    meta = {
        "num_arms": NUM_ARMS, "num_runs": args.num_runs, "horizon": args.horizon,
        "change_step": args.change_step, "seed": args.seed, "checkpoint": CHECKPOINT,
    }
    (args.output_dir / "nonstationary_meta.json").write_text(json.dumps(meta, indent=2))
    if not args.no_plot:
        from experiments.exp1_nonstationary.plot import plot_from_directory

        for path in plot_from_directory(args.output_dir, args.output_dir):
            print(f"saved {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
