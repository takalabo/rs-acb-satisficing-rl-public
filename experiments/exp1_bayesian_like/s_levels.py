"""ACB alone at three satisfaction levels (paper Sec. 5, Fig. 3 (d)).

Runs only ACB on the Experiment 1 task (arms `[0.2, 0.8]`, 10,000 steps, the
first 100 steps alternate between the arms, greedy afterwards) with

- `S = 0.1`: below both arms (both arms satisfy `S`),
- `S = 0.6`: between the arms (only arm 2 satisfies `S`),
- `S = 0.9`: above both arms (unattainable).

Every other setting follows Experiment 1 (`run.py`): ACB starts every arm at
`S` with initial count `1e-4`. Traces are averaged over 100 simulations
(simulation `i` uses environment seed `seed + i`).

    PYTHONPATH=src python experiments/exp1_bayesian_like/s_levels.py --output-dir outputs/exp1_s_levels
    PYTHONPATH=src python experiments/exp1_bayesian_like/s_levels.py --plot-only --output-dir outputs/exp1_s_levels
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence
import argparse
import sys

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

if __package__ is None or __package__ == "":
    repo_root = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(repo_root))
    sys.path.insert(0, str(repo_root / "src"))

from rs_acb.bandit import BernoulliBandit  # noqa: E402
from rs_acb.plotting import paper_style, save_figure  # noqa: E402
from rs_acb.stats import bootstrap_trace_ci  # noqa: E402
from rs_acb.table_io import read_table, select, unique_in_order, write_table  # noqa: E402
from experiments.exp1_bayesian_like.methods import ACB  # noqa: E402
from experiments.exp1_bayesian_like.run import (  # noqa: E402
    DEFAULT_FORCED_STEPS,
    DEFAULT_HORIZON,
    DEFAULT_INITIAL_TRIAL_COUNT,
    DEFAULT_PROBABILITIES,
)

LEVELS = (0.1, 0.6, 0.9)
DEFAULT_NUM_RUNS = 100
FIELDS = ("estimates", "internal_counts")
# Columns of the traces: the mean and the bounds of its 95% confidence interval.
COLUMNS = tuple(field + suffix for field in FIELDS for suffix in ("", "_ci_low", "_ci_high"))

# Pink, purple and black: none of the colors that Fig. 3 (a)-(c) use for the methods.
LEVEL_COLORS = ("#CC79A7", "#6A3D9A", "#222222")
LEVEL_MARKERS = ("o", "s", "^")
CI_ALPHA = 0.25
ARM_STYLES = ("-", (0, (4, 2)))


def run_levels(*, num_runs: int, horizon: int, seed: int) -> dict[float, dict[str, np.ndarray]]:
    """Mean ACB traces and their 95% CI bounds, shape `(T, K)`, for every level `S`."""

    probabilities = np.asarray(DEFAULT_PROBABILITIES, dtype=float)
    num_arms = probabilities.size
    traces: dict[float, dict[str, np.ndarray]] = {}
    for level in LEVELS:
        runs = {key: np.empty((num_runs, horizon, num_arms)) for key in FIELDS}
        for run_index in range(num_runs):
            agent = ACB(
                num_arms,
                satisfaction_level=level,
                initial_action_value=level,
                initial_trial_count=DEFAULT_INITIAL_TRIAL_COUNT,
            )
            env = BernoulliBandit(probabilities=probabilities, seed=seed + run_index)
            for t in range(horizon):
                # State at the start of step t, before its update (as in Fig. 3 (a)-(c)).
                runs["estimates"][run_index, t] = agent.estimates()
                runs["internal_counts"][run_index, t] = agent.internal_counts()
                action = agent.select(t % num_arms if t < DEFAULT_FORCED_STEPS else None)
                agent.update(action, env.pull(action))
        traces[level] = {}
        for field, values in runs.items():
            low, high = bootstrap_trace_ci(values)
            traces[level].update({field: values.mean(axis=0), f"{field}_ci_low": low, f"{field}_ci_high": high})
    return traces


def build_table(traces: dict[float, dict[str, np.ndarray]]) -> dict[str, list]:
    table: dict[str, list] = {name: [] for name in ("S", "step", "arm") + COLUMNS}
    for level, fields in traces.items():
        horizon, num_arms = fields["estimates"].shape
        for arm in range(num_arms):
            table["S"].extend([level] * horizon)
            table["step"].extend(list(range(1, horizon + 1)))
            table["arm"].extend([arm + 1] * horizon)
            for field in COLUMNS:
                table[field].extend(list(fields[field][:, arm]))
    return table


def traces_from_table(table) -> dict[float, dict[str, np.ndarray]]:
    traces: dict[float, dict[str, np.ndarray]] = {}
    for level in unique_in_order(table["S"]):
        rows = select(table, S=level)
        arms = sorted(set(rows["arm"].astype(int)))
        traces[float(level)] = {
            field: np.column_stack([select(rows, arm=float(a))[field] for a in arms]) for field in COLUMNS
        }
    return traces


def save_s_levels_figure(
    traces: dict[float, dict[str, np.ndarray]], path: str | Path, *, usetex: bool | None = None
) -> list[Path]:
    """Internal counts (left) and posterior means (right); color: `S`, line style: arm, bands: 95% CI."""

    levels = list(traces)
    horizon, num_arms = traces[levels[0]]["estimates"].shape
    steps = np.arange(1, horizon + 1)
    # Staggered marker positions so that overlapping lines (S = 0.1 and 0.6 share
    # the same counts) stay distinguishable.
    base = np.geomspace(1, horizon, 11)
    ratio = base[1] / base[0]
    markevery = [
        np.unique(np.clip(np.round(base * ratio ** (i / len(levels))).astype(int) - 1, 0, horizon - 1))
        for i in range(len(levels))
    ]
    panels = (
        ("internal_counts", r"internal count $n_i + 1$", "Memory persistence"),
        ("estimates", "posterior mean", "Belief relaxation"),
    )
    with paper_style(usetex):
        fig, axes = plt.subplots(1, 2, figsize=(8.1, 1.9), dpi=300)
        for ax, (field, ylabel, title) in zip(axes, panels):
            ax.set_title(title, fontsize=11)
            for i, level in enumerate(levels):
                for arm in range(num_arms):
                    # + 1 keeps counts near zero visible on the log axis.
                    offset = 1.0 if field == "internal_counts" else 0.0
                    y, low, high = (
                        traces[level][field + suffix][:, arm] + offset for suffix in ("", "_ci_low", "_ci_high")
                    )
                    ax.fill_between(steps, low, high, color=LEVEL_COLORS[i], alpha=CI_ALPHA, lw=0, zorder=1)
                    ax.plot(
                        steps, y, color=LEVEL_COLORS[i], ls=ARM_STYLES[arm], lw=1.0,
                        marker=LEVEL_MARKERS[i], ms=2.5, markevery=markevery[i], alpha=0.9,
                    )
                if field == "estimates":
                    ax.axhline(level, color=LEVEL_COLORS[i], lw=0.6, ls=":", alpha=0.8)
            ax.set_xscale("log")
            ax.axvline(DEFAULT_FORCED_STEPS, color="black", lw=0.5, alpha=0.3)
            if field == "internal_counts":
                ax.set_yscale("log")
            else:
                for p in DEFAULT_PROBABILITIES:
                    ax.axhline(p, color="black", lw=0.6, ls="--", alpha=0.4)
                ax.set_ylim(0.0, 1.0)
            ax.set_xlim(0.8, horizon * 1.3)
            ax.set_xlabel("step")
            ax.set_ylabel(ylabel)
        handles = [
            Line2D([], [], color=LEVEL_COLORS[i], marker=LEVEL_MARKERS[i], ms=4, label=rf"$S = {s:g}$")
            for i, s in enumerate(levels)
        ] + [
            Line2D([], [], color="0.25", ls=ARM_STYLES[a], label=rf"Arm {a + 1} ($E[r_{a + 1}] = {p:g}$)")
            for a, p in enumerate(DEFAULT_PROBABILITIES)
        ]
        fig.legend(
            handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.95), ncol=len(handles),
            frameon=False, fontsize=10, handlelength=2.2, columnspacing=1.0,
        )
        fig.tight_layout(w_pad=2.0)
        return save_figure(fig, path)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="ACB at three satisfaction levels, Fig. 3 (d).")
    parser.add_argument("--num-runs", type=int, default=DEFAULT_NUM_RUNS)
    parser.add_argument("--horizon", type=int, default=DEFAULT_HORIZON)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--plot-only", action="store_true", help="redraw from the saved CSV")
    args = parser.parse_args(argv)

    csv_path = args.output_dir / "exp1_s_levels_traces.csv"
    if args.plot_only:
        traces = traces_from_table(read_table(csv_path))
    else:
        traces = run_levels(num_runs=args.num_runs, horizon=args.horizon, seed=args.seed)
        write_table(csv_path, build_table(traces))
    for level, fields in traces.items():
        print(
            f"S = {level:g}: final estimates = {np.round(fields['estimates'][-1], 4).tolist()}, "
            f"final counts = {np.round(fields['internal_counts'][-1], 1).tolist()}"
        )
    for path in save_s_levels_figure(traces, args.output_dir / "bayes-compared-results-s-levels"):
        print(f"saved {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
