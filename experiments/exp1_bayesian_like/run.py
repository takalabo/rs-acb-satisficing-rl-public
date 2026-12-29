"""Entry point for Experiment 1 (paper Sec. 5).

Fig. 3 (a)-(c): compares the internal dynamics of Standard-Bayes, Forgetful-Bayes, ACB, and
FQL on a two-armed Bernoulli bandit with reward probabilities `[0.2, 0.8]`.
Arms are forced to alternate for the first 100 steps; afterwards every method
acts greedily on its own estimate. Traces are averaged over simulations.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence
import argparse
import json
import sys

import numpy as np

if __package__ is None or __package__ == "":
    repo_root = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(repo_root))
    sys.path.insert(0, str(repo_root / "src"))

from rs_acb.bandit import BernoulliBandit  # noqa: E402
from rs_acb.stats import bootstrap_trace_ci  # noqa: E402
from rs_acb.table_io import select, unique_in_order, write_table  # noqa: E402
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
DEFAULT_GAMMA = 0.95

AGENT_LABELS = (
    "Standard-Bayes",
    "Forgetful-Bayes",
    "Attention-competitive-Bayes",
    "FQL",
)


@dataclass
class Experiment1Log:
    """Per-agent traces averaged over simulations; arrays have shape `(T, K)`.

    `ci_low` and `ci_high` hold the bounds of the 95% bootstrap confidence
    interval of the mean for every field of `TRACE_FIELDS`.
    """

    probabilities: list[float]
    forced_steps: int
    estimates: np.ndarray
    internal_counts: np.ndarray
    initial_alpha: np.ndarray
    initial_beta: np.ndarray
    initial_mean: np.ndarray
    ci_low: dict[str, np.ndarray]
    ci_high: dict[str, np.ndarray]


def _make_agents(
    num_arms: int,
    *,
    alpha0: float,
    beta0: float,
    gamma: float,
    satisfaction_level: float,
    initial_trial_count: float,
    fql_learning_rate: float,
    fql_forgetting_rate: float,
) -> dict[str, object]:
    # ACB starts every arm at S and FQL at mu (paper Sec. 5.1: both 0.6). FQL
    # relaxes toward the prior mean of the Bayes models, mu = alpha0 / (alpha0 + beta0).
    mu = alpha0 / (alpha0 + beta0)
    return {
        "Standard-Bayes": StandardBayes(num_arms, alpha0=alpha0, beta0=beta0),
        "Forgetful-Bayes": ForgetfulBayes(num_arms, alpha0=alpha0, beta0=beta0, gamma=gamma),
        "Attention-competitive-Bayes": ACB(
            num_arms,
            satisfaction_level=satisfaction_level,
            initial_action_value=satisfaction_level,
            initial_trial_count=initial_trial_count,
        ),
        "FQL": FQL(
            num_arms,
            mu=mu,
            initial_action_value=mu,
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
    gamma: float = DEFAULT_GAMMA,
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

    keys = ("estimates", "internal_counts", "initial_alpha", "initial_beta")
    traces = {
        label: {key: np.empty((num_runs, horizon, num_arms)) for key in keys} for label in AGENT_LABELS
    }

    for run_index in range(num_runs):
        env_seed = seed + run_index
        agents = _make_agents(
            num_arms,
            alpha0=alpha0,
            beta0=beta0,
            gamma=gamma,
            satisfaction_level=satisfaction_level,
            initial_trial_count=initial_trial_count,
            fql_learning_rate=fql_learning_rate,
            fql_forgetting_rate=fql_forgetting_rate,
        )
        for label, agent in agents.items():
            env = BernoulliBandit(probabilities=np.asarray(probabilities), seed=env_seed)
            trace = traces[label]
            for t in range(horizon):
                # Record the state at the start of step t, before its update
                # (step 1 shows the initial prior).
                initial_alpha, initial_beta = agent.initial_prior()
                trace["estimates"][run_index, t] = agent.estimates()
                trace["internal_counts"][run_index, t] = agent.internal_counts()
                trace["initial_alpha"][run_index, t] = initial_alpha
                trace["initial_beta"][run_index, t] = initial_beta

                forced = int(forced_actions[t]) if t < forced_steps else None
                action = agent.select(forced)
                agent.update(action, env.pull(action))

    logs: dict[str, Experiment1Log] = {}
    for label in AGENT_LABELS:
        runs = traces[label]
        mean = {key: value.mean(axis=0) for key, value in runs.items()}
        runs["initial_mean"] = runs["initial_alpha"] / (runs["initial_alpha"] + runs["initial_beta"])
        intervals = {field: bootstrap_trace_ci(runs[field]) for field in TRACE_FIELDS}
        logs[label] = Experiment1Log(
            probabilities=probabilities,
            forced_steps=forced_steps,
            initial_mean=mean["initial_alpha"] / (mean["initial_alpha"] + mean["initial_beta"]),
            ci_low={field: low for field, (low, _) in intervals.items()},
            ci_high={field: high for field, (_, high) in intervals.items()},
            **mean,
        )
    return logs


TRACE_FIELDS = ("estimates", "internal_counts", "initial_alpha", "initial_beta", "initial_mean")


def build_trace_table(logs: dict[str, Experiment1Log]) -> dict[str, list]:
    """Per-step traces of every agent and arm (one row per agent, step, and arm)."""

    columns = [name for field in TRACE_FIELDS for name in (field, f"{field}_ci_low", f"{field}_ci_high")]
    table: dict[str, list] = {name: [] for name in ["agent", "step", "arm"] + columns}
    for label, log in logs.items():
        horizon, num_arms = log.estimates.shape
        for arm in range(num_arms):
            table["agent"].extend([label] * horizon)
            table["step"].extend(list(range(1, horizon + 1)))
            table["arm"].extend([arm + 1] * horizon)
            for field in TRACE_FIELDS:
                table[field].extend(list(getattr(log, field)[:, arm]))
                table[f"{field}_ci_low"].extend(list(log.ci_low[field][:, arm]))
                table[f"{field}_ci_high"].extend(list(log.ci_high[field][:, arm]))
    return table


def logs_from_table(table, *, probabilities: Sequence[float], forced_steps: int) -> dict[str, Experiment1Log]:
    """Rebuild `Experiment1Log`s from a table written by `build_trace_table`."""

    logs: dict[str, Experiment1Log] = {}
    for label in unique_in_order(table["agent"]):
        rows = select(table, agent=label)
        arms = sorted(set(rows["arm"].astype(int)))
        by_arm = [select(rows, arm=float(a)) for a in arms]
        arrays, low, high = (
            {field: np.column_stack([arm_rows[field + suffix] for arm_rows in by_arm]) for field in TRACE_FIELDS}
            for suffix in ("", "_ci_low", "_ci_high")
        )
        logs[label] = Experiment1Log(
            probabilities=[float(p) for p in probabilities], forced_steps=int(forced_steps),
            ci_low=low, ci_high=high, **arrays
        )
    return logs


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Experiment 1, Fig. 3 (a)-(c) (paper Sec. 5).")
    parser.add_argument("--num-runs", type=int, default=DEFAULT_NUM_RUNS)
    parser.add_argument("--horizon", type=int, default=DEFAULT_HORIZON)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--no-plot", action="store_true", help="write the data only; draw the figure later with plot.py")
    args = parser.parse_args(argv)

    logs = run_experiment1(num_runs=args.num_runs, horizon=args.horizon, seed=args.seed)
    for label, log in logs.items():
        print(
            f"{label}: final estimates = {np.round(log.estimates[-1], 4).tolist()}, "
            f"final internal counts = {np.round(log.internal_counts[-1], 2).tolist()}"
        )

    write_table(args.output_dir / "exp1_traces.csv", build_trace_table(logs))
    meta = {
        "probabilities": list(DEFAULT_PROBABILITIES), "forced_steps": DEFAULT_FORCED_STEPS,
        "num_runs": args.num_runs, "horizon": args.horizon, "seed": args.seed,
    }
    (args.output_dir / "exp1_meta.json").write_text(json.dumps(meta, indent=2))
    if not args.no_plot:
        from experiments.exp1_bayesian_like.plot import plot_from_directory

        for path in plot_from_directory(args.output_dir, args.output_dir):
            print(f"saved {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
