"""Entry point for Experiment 1 (paper Sec. 5).

Compares the internal dynamics of Standard-Bayes, Forgetful-Bayes, ACB, and
FQL on a two-armed Bernoulli bandit with reward probabilities `[0.2, 0.8]`.
Arms are forced to alternate for the first 100 steps; afterwards every method
acts greedily on its own estimate. Traces are averaged over simulations.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence
import argparse
import sys

import numpy as np

if __package__ is None or __package__ == "":
    repo_root = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(repo_root))
    sys.path.insert(0, str(repo_root / "src"))

from rs_acb.bandit import BernoulliBandit  # noqa: E402
from experiments.exp1_bayesian_like.methods import ACB, FQL, ForgetfulBayes, StandardBayes  # noqa: E402

# Paper defaults (Sec. 5.1 and Fig. 3).
DEFAULT_PROBABILITIES = (0.2, 0.8)
DEFAULT_NUM_RUNS = 10
DEFAULT_HORIZON = 10_000
DEFAULT_FORCED_STEPS = 100
DEFAULT_SATISFACTION_LEVEL = 0.6
DEFAULT_ALPHA0 = 2.4
DEFAULT_BETA0 = 1.6
DEFAULT_INITIAL_TRIAL_COUNT = 1e-4
DEFAULT_FQL_LEARNING_RATE = 0.1
DEFAULT_FQL_FORGETTING_RATE = 0.8
# Not stated in the paper; value used by the original notebook.
DEFAULT_DBM_GAMMA = 0.95

AGENT_LABELS = (
    "Standard-Bayes",
    "Forgetful-Bayes",
    "Attention-competitive-Bayes",
    "FQL",
)


@dataclass
class Experiment1Log:
    """Per-agent traces averaged over simulations; arrays have shape `(T, K)`."""

    probabilities: list[float]
    forced_steps: int
    estimates: np.ndarray
    internal_counts: np.ndarray
    initial_alpha: np.ndarray
    initial_beta: np.ndarray
    initial_mean: np.ndarray
    selection_rate: np.ndarray


def _make_agents(
    num_arms: int,
    *,
    alpha0: float,
    beta0: float,
    dbm_gamma: float,
    satisfaction_level: float,
    initial_trial_count: float,
    fql_learning_rate: float,
    fql_forgetting_rate: float,
) -> dict[str, object]:
    # ACB and FQL start every arm at the prior mean S (= mu) (paper Sec. 5.1).
    return {
        "Standard-Bayes": StandardBayes(num_arms, alpha0=alpha0, beta0=beta0),
        "Forgetful-Bayes": ForgetfulBayes(num_arms, alpha0=alpha0, beta0=beta0, gamma=dbm_gamma),
        "Attention-competitive-Bayes": ACB(
            num_arms,
            satisfaction_level=satisfaction_level,
            initial_action_value=satisfaction_level,
            initial_trial_count=initial_trial_count,
        ),
        "FQL": FQL(
            num_arms,
            mu=satisfaction_level,
            initial_action_value=satisfaction_level,
            initial_trial_count=initial_trial_count,
            learning_rate=fql_learning_rate,
            forgetting_rate=fql_forgetting_rate,
        ),
    }


def run_experiment1(
    *,
    probabilities: Sequence[float] = DEFAULT_PROBABILITIES,
    num_runs: int = DEFAULT_NUM_RUNS,
    horizon: int = DEFAULT_HORIZON,
    seed: int = 0,
    forced_steps: int = DEFAULT_FORCED_STEPS,
    alpha0: float = DEFAULT_ALPHA0,
    beta0: float = DEFAULT_BETA0,
    dbm_gamma: float = DEFAULT_DBM_GAMMA,
    satisfaction_level: float = DEFAULT_SATISFACTION_LEVEL,
    initial_trial_count: float = DEFAULT_INITIAL_TRIAL_COUNT,
    fql_learning_rate: float = DEFAULT_FQL_LEARNING_RATE,
    fql_forgetting_rate: float = DEFAULT_FQL_FORGETTING_RATE,
) -> dict[str, Experiment1Log]:
    """Run the four agents and return their simulation-averaged traces.

    Simulation `i` uses environment seed `seed + i`; within a simulation every
    agent sees a bandit with that same seed.
    """

    probabilities = [float(p) for p in probabilities]
    num_arms = len(probabilities)
    forced_actions = np.arange(forced_steps) % num_arms

    keys = ("estimates", "internal_counts", "initial_alpha", "initial_beta", "selection_rate")
    sums = {label: {key: np.zeros((horizon, num_arms)) for key in keys} for label in AGENT_LABELS}

    for run_index in range(num_runs):
        env_seed = seed + run_index
        agents = _make_agents(
            num_arms,
            alpha0=alpha0,
            beta0=beta0,
            dbm_gamma=dbm_gamma,
            satisfaction_level=satisfaction_level,
            initial_trial_count=initial_trial_count,
            fql_learning_rate=fql_learning_rate,
            fql_forgetting_rate=fql_forgetting_rate,
        )
        for label, agent in agents.items():
            env = BernoulliBandit(probabilities=np.asarray(probabilities), seed=env_seed)
            acc = sums[label]
            for t in range(horizon):
                forced = int(forced_actions[t]) if t < forced_steps else None
                action = agent.select(forced)
                agent.update(action, env.pull(action))

                initial_alpha, initial_beta = agent.initial_prior()
                acc["estimates"][t] += agent.estimates()
                acc["internal_counts"][t] += agent.internal_counts()
                acc["initial_alpha"][t] += initial_alpha
                acc["initial_beta"][t] += initial_beta
                acc["selection_rate"][t, action] += 1.0

    logs: dict[str, Experiment1Log] = {}
    for label in AGENT_LABELS:
        mean = {key: value / num_runs for key, value in sums[label].items()}
        logs[label] = Experiment1Log(
            probabilities=probabilities,
            forced_steps=forced_steps,
            initial_mean=mean["initial_alpha"] / (mean["initial_alpha"] + mean["initial_beta"]),
            **mean,
        )
    return logs


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run Experiment 1 (paper Sec. 5).")
    parser.add_argument("--num-runs", type=int, default=DEFAULT_NUM_RUNS)
    parser.add_argument("--horizon", type=int, default=DEFAULT_HORIZON)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output-dir", type=Path, default=None)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    logs = run_experiment1(num_runs=args.num_runs, horizon=args.horizon, seed=args.seed)
    for label, log in logs.items():
        print(
            f"{label}: final estimates = {np.round(log.estimates[-1], 4).tolist()}, "
            f"final internal counts = {np.round(log.internal_counts[-1], 2).tolist()}"
        )
    if args.output_dir is not None:
        from experiments.exp1_bayesian_like.plotting import save_experiment1_figure

        path = save_experiment1_figure(logs, args.output_dir)
        print(f"saved {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
