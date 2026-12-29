"""Draw Fig. 5 from saved CSV data (no simulation).

Mean cumulative regret with 95% bootstrap CI bands for `S = S_opt` (left) and
`S = 1.0` (right). The y axis is linear below 10 and logarithmic above.
Reads `exp2_checkpoints.csv` written by `run.py`.

    PYTHONPATH=src python experiments/exp2_satisficing_rl/plot.py \\
        --input-dir outputs/exp2 --output-dir outputs/exp2
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence
import argparse
import sys

import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter

if __package__ is None or __package__ == "":
    repo_root = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(repo_root))
    sys.path.insert(0, str(repo_root / "src"))

from rs_acb.plotting import LINE_ALPHA, METHOD_STYLES, paper_style, save_figure  # noqa: E402
from rs_acb.table_io import read_table, select  # noqa: E402

PANELS = (
    ("s_opt", r"(a) $S = S_{\mathrm{opt}}$ (or $S_0 = S_{\mathrm{opt}}$)"),
    ("s_1_0", r"(b) $S = 1.0$ (or $S_0 = 1.0$)"),
)


def plot_from_directory(input_dir: str | Path, output_dir: str | Path, *, usetex: bool | None = None) -> list[Path]:
    table = read_table(Path(input_dir) / "exp2_checkpoints.csv")
    with paper_style(usetex):
        fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.4), dpi=300)
        for ax, (case, title) in zip(axes, PANELS):
            top = 0.0
            for index, (method, style) in enumerate(METHOD_STYLES.items()):
                rows = select(table, case=case, method=method)
                steps = rows["step"]
                top = max(top, float(rows["ci_high"].max()))
                # Shift the markers of each method so that overlapping curves stay visible.
                interval = max(1, steps.size // 6)
                ax.plot(
                    steps, rows["mean"], markersize=3.5, linewidth=1.1, alpha=LINE_ALPHA,
                    markevery=slice(index * interval // len(METHOD_STYLES), None, interval), **style,
                )
                ax.fill_between(steps, rows["ci_low"], rows["ci_high"], color=style["color"], alpha=0.15, linewidth=0)
            ax.set_yscale("symlog", linthresh=10)
            ax.set_ylim(0, 1.5 * top)
            ax.set_xlim(0, None)
            formatter = ScalarFormatter(useMathText=True)
            formatter.set_powerlimits((0, 0))
            ax.xaxis.set_major_formatter(formatter)
            ax.set_xlabel("step")
            ax.set_title(title, fontsize=8, pad=3)
        axes[0].set_ylabel("regret")
        handles, labels = axes[0].get_legend_handles_labels()
        fig.subplots_adjust(left=0.07, right=0.99, bottom=0.17, top=0.78, wspace=0.18)
        fig.legend(
            handles, labels, loc="lower center", bbox_to_anchor=(0.53, 0.82), ncol=5, frameon=False,
            fontsize=7, columnspacing=1.0, handlelength=2.2,
        )
        return save_figure(fig, Path(output_dir) / "compare-satisficing-rl-regret-row", pad_inches=0.02)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Redraw Fig. 5 from CSV data.")
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    for path in plot_from_directory(args.input_dir, args.output_dir):
        print(f"saved {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
