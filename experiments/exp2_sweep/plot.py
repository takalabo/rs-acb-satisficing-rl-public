"""Draw Fig. 6 from saved CSV data (no simulation).

Final regret (mean with a 95% bootstrap CI band) against `S`, one panel per
`K`. The y axis is linear below 10 and logarithmic above. TS and UCB1 do not
use `S` and are horizontal lines; thin gray lines mark the reward
probabilities of the arms. The methods are drawn in the reverse order of the
legend. Reads `sweep_summary.csv` written by `run.py`.

    PYTHONPATH=src python experiments/exp2_sweep/plot.py \\
        --input-dir outputs/exp2_sweep --output-dir outputs/exp2_sweep
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence
import argparse
import sys

import matplotlib.pyplot as plt
import numpy as np

if __package__ is None or __package__ == "":
    repo_root = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(repo_root))
    sys.path.insert(0, str(repo_root / "src"))

from rs_acb.bandit import evenly_spaced_probabilities  # noqa: E402
from rs_acb.plotting import LINE_ALPHA, METHOD_STYLES, paper_style, save_figure  # noqa: E402
from rs_acb.table_io import read_table, select, unique_in_order  # noqa: E402

ARM_LABEL = r"$E[r_i]$ of the arms"


def plot_from_directory(input_dir: str | Path, output_dir: str | Path, *, usetex: bool | None = None) -> list[Path]:
    table = read_table(Path(input_dir) / "sweep_summary.csv")
    arm_counts = [int(k) for k in unique_in_order(table["num_arms"])]
    methods = unique_in_order(table["method"])
    ticks = np.round(np.linspace(0.0, 1.0, 6), 1)
    with paper_style(usetex):
        fig, axes = plt.subplots(1, len(arm_counts), figsize=(7.0, 2.1), dpi=300, sharey=True, sharex=True)
        for ax, num_arms in zip(axes, arm_counts):
            for method in reversed(methods):  # the first method in the legend is drawn on top
                rows = select(table, num_arms=num_arms, method=method)
                style = METHOD_STYLES[method]
                if np.isnan(rows["S"][0]):  # the method does not use S
                    ax.axhline(
                        rows["mean"][0], color=style["color"], ls=style["linestyle"], lw=0.9, alpha=LINE_ALPHA,
                        label=style["label"],
                    )
                    ax.axhspan(rows["ci_low"][0], rows["ci_high"][0], color=style["color"], alpha=0.08, lw=0)
                    continue
                ax.plot(rows["S"], rows["mean"], ms=3, lw=1.0, alpha=LINE_ALPHA, **style)
                ax.fill_between(rows["S"], rows["ci_low"], rows["ci_high"], color=style["color"], alpha=0.15, lw=0)
            for i, probability in enumerate(evenly_spaced_probabilities(num_arms)):
                ax.axvline(probability, color="0.8", ls="-", lw=0.5, zorder=0, label=ARM_LABEL if i == 0 else None)
            ax.set_xticks(ticks)
            ax.set_xticklabels([rf"${v:g}$" for v in ticks], fontsize=6.5)
            ax.set_xlim(-0.05, 1.05)
            ax.tick_params(axis="x", which="minor", bottom=False, top=False)
            ax.set_yscale("symlog", linthresh=10)
            ax.set_ylim(0, 1.5 * float(table["ci_high"].max()))
            ax.set_title(rf"$K = {num_arms}$", fontsize=8, pad=3)
        axes[0].set_ylabel("final regret")
        fig.supxlabel(r"satisfaction level $S$ ($S_0$ for methods that adjust $S$)", fontsize=8, y=0.02)
        fig.subplots_adjust(left=0.07, right=0.995, bottom=0.19, top=0.74, wspace=0.08)
        handles, labels = axes[0].get_legend_handles_labels()
        by_label = dict(zip(labels, handles))
        order = [METHOD_STYLES[method]["label"] for method in methods] + [ARM_LABEL]
        fig.legend(
            [by_label[label] for label in order], order, loc="lower center", bbox_to_anchor=(0.53, 0.8),
            ncol=4, frameon=False, fontsize=7, columnspacing=1.0, handlelength=2.2,
        )
        return save_figure(fig, Path(output_dir) / "compare-satisficing-rl-sweep")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Redraw Fig. 6 from CSV data.")
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    for path in plot_from_directory(args.input_dir, args.output_dir):
        print(f"saved {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
