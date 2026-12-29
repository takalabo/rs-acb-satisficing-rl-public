"""Draw Fig. 4 from saved CSV data (no simulation).

(a) cumulative regret in the stationary task, (b) in the shuffled task, and
(c) final regret, shuffled vs. stationary. Bands and error bars are 95%
bootstrap confidence intervals of the mean. The models use the names, colors,
markers, and legend order of Fig. 3.

    PYTHONPATH=src python experiments/exp1_nonstationary/plot.py \\
        --input-dir outputs/exp1_nonstationary --output-dir outputs/exp1_nonstationary
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence
import argparse
import json
import sys

import matplotlib.pyplot as plt
import numpy as np

if __package__ is None or __package__ == "":
    repo_root = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(repo_root))
    sys.path.insert(0, str(repo_root / "src"))

from rs_acb.plotting import paper_style, save_figure  # noqa: E402
from rs_acb.stats import bootstrap_mean_ci  # noqa: E402
from rs_acb.table_io import read_table, select  # noqa: E402

MODEL_STYLES = {
    "Standard-Bayes": {"color": "#0C5DA5", "marker": "o"},
    "Forgetful-Bayes": {"color": "#00B945", "marker": "s"},
    "Attention-competitive-Bayes": {"color": "#FF9500", "marker": "x"},
    "FQL": {"color": "#FF2C00", "marker": "^"},
}


def _final_regret(runs, model: str, environment: str) -> tuple[float, np.ndarray]:
    """Mean final regret and its error-bar lengths `[[mean - low], [high - mean]]`."""

    values = np.asarray(select(runs, model=model, environment=environment)["final_regret"], dtype=float)
    mean = float(values.mean())
    low, high = bootstrap_mean_ci(values)
    return mean, np.array([[mean - float(low)], [float(high) - mean]])


def plot_from_directory(input_dir: str | Path, output_dir: str | Path, *, usetex: bool | None = None) -> list[Path]:
    input_dir = Path(input_dir)
    meta = json.loads((input_dir / "nonstationary_meta.json").read_text())
    runs = read_table(input_dir / "nonstationary_runs.csv")
    curves = read_table(input_dir / "nonstationary_curves.csv")
    horizon = meta["horizon"]
    marks = np.linspace(0, horizon, 9)[1:]
    ymax = 1.05 * max(np.asarray(select(curves, model=m)["ci_high"], dtype=float).max() for m in MODEL_STYLES)

    with paper_style(usetex):
        # Column 3 is an empty spacer that leaves room for the y label of (c).
        fig, grid = plt.subplots(
            1, 4, figsize=(7.0, 2.0), dpi=300, gridspec_kw={"width_ratios": [1, 1, 0.22, 1], "wspace": 0.1}
        )
        grid[2].axis("off")
        panels = ((grid[0], "stationary", "(a) stationary task"), (grid[1], "shuffled", "(b) shuffled task"))
        for ax, environment, title in panels:
            for model, style in MODEL_STYLES.items():
                rows = select(curves, model=model, environment=environment)
                steps = np.asarray(rows["step"], dtype=float)
                means = np.asarray(rows["mean"], dtype=float)
                ax.fill_between(
                    steps, np.asarray(rows["ci_low"], dtype=float), np.asarray(rows["ci_high"], dtype=float),
                    color=style["color"], alpha=0.2, lw=0,
                )
                ax.plot(steps, means, color=style["color"], lw=1.0)
                at = np.searchsorted(steps, marks).clip(max=len(steps) - 1)
                ax.plot(steps[at], means[at], ls="none", color=style["color"], marker=style["marker"], ms=3)
            if environment == "shuffled":
                ax.axvline(meta["change_step"], color="black", lw=0.5, alpha=0.3)
            ax.set_xlim(0, horizon)
            ax.set_ylim(0, ymax)
            ax.set_xticks(np.arange(0, horizon + 1, 10_000))
            # (b) drops its "0" so that it does not run into the last label of (a).
            ax.set_xticklabels(
                [f"{int(x / 1000)}k" if x else ("0" if environment == "stationary" else "") for x in ax.get_xticks()]
            )
            ax.set_xlabel("step")
            ax.set_title(title, fontsize=8)
        grid[0].set_ylabel("cumulative regret")
        grid[1].tick_params(labelleft=False)

        ax = grid[3]
        for model, style in MODEL_STYLES.items():
            (x, x_error), (y, y_error) = (_final_regret(runs, model, env) for env in ("shuffled", "stationary"))
            ax.errorbar(
                x, y, xerr=x_error, yerr=y_error, color=style["color"], marker=style["marker"],
                ms=4, lw=0.8, capsize=1.5,
            )
        ax.set_xlim(left=0)
        ax.set_ylim(bottom=0)
        ax.set_xlabel("shuffled task")
        ax.set_ylabel("stationary task")
        ax.set_title("(c) final regret", fontsize=8)

        handles = [plt.Line2D([], [], ms=4, lw=1.0, label=model, **style) for model, style in MODEL_STYLES.items()]
        fig.subplots_adjust(left=0.08, right=0.99, bottom=0.22, top=0.86)
        fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.53, 0.95), ncol=4, fontsize=7, frameon=False)
        return save_figure(fig, Path(output_dir) / "nonstationary_row")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Redraw Fig. 4 from CSV data.")
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    for path in plot_from_directory(args.input_dir, args.output_dir):
        print(f"saved {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
