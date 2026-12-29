"""Fig. 3 (a)-(c) of the paper, one PDF per row.

`bayes-compared-results-top.pdf` (internal action counts, with the note and
legend), `-middle.pdf` (posterior mean), and `-bottom.pdf` (initial belief
alpha_0, beta_0, and alpha_0 / (alpha_0 + beta_0)). Bands show the 95%
confidence intervals of the mean.

The paper figure was rendered with matplotlib 3.10.0 and LaTeX
(`text.usetex`). Other matplotlib versions choose different log-axis tick
labels, so a warning is issued. Without a LaTeX installation the text is
rendered with matplotlib's Computer Modern math text (same layout, slightly
different glyph metrics).
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Mapping
import warnings

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import scienceplots  # noqa: F401

from rs_acb.plotting.style import latex_available

if TYPE_CHECKING:
    from .run import Experiment1Log


AGENT_LABELS = [
    "Standard-Bayes",
    "Forgetful-Bayes",
    "Attention-competitive-Bayes",
    "FQL",
]

LINE_MARKERS = {
    "Standard-Bayes": "o",
    "Forgetful-Bayes": "s",
    "Attention-competitive-Bayes": "x",
    "FQL": "^",
}

# Steps (1-based) that carry a marker, read from the paper figure. Standard-Bayes
# uses round(geomspace(1, 10^4, 10)); the others are staggered so that markers of
# overlapping lines stay visible.
LOG_MARKER_STEPS = {
    "Standard-Bayes": [1, 3, 8, 22, 60, 167, 464, 1292, 3594, 10000],
    "Forgetful-Bayes": [1, 4, 11, 31, 84, 235, 655, 1825, 5076, 10000],
    "Attention-competitive-Bayes": [1, 2, 6, 16, 43, 119, 329, 915, 2545, 7080],
    "FQL": [1, 5, 15, 43, 119, 332, 925, 2577, 7170, 10000],
}

# Font sizes.
IN_GRAPH_FONT_SIZE = 10
LEGEND_FONT_SIZE = 10
OUT_GRAPH_TEXT_FONT_SIZE = 10
X_LABEL_FONT_SIZE = 10
Y_LABEL_FONT_SIZE = 10
GRAPH_TITLE_FONT_SIZE = 10

# Opacity of the confidence bands.
CI_ALPHA = 0.25

PAPER_MATPLOTLIB_VERSION = "3.10.0"

FILE_NAMES = {
    "top": "bayes-compared-results-top.pdf",
    "middle": "bayes-compared-results-middle.pdf",
    "bottom": "bayes-compared-results-bottom.pdf",
}

COUNTS = "Internal Action Counts"
POSTERIOR = "Posterior Mean"
ALPHA = r"Initial Belief ($\alpha_0$)"
BETA = r"Initial Belief ($\beta_0$)"
INIT_MEAN = "Initial Belief Exp"

METRICS = {
    COUNTS: {"ylabel": "internal action counts", "field": "internal_counts"},
    POSTERIOR: {"ylabel": "posterior mean", "field": "estimates"},
    ALPHA: {"ylabel": r"$\alpha_0$", "field": "initial_alpha"},
    BETA: {"ylabel": r"$\beta_0$", "field": "initial_beta"},
    INIT_MEAN: {"ylabel": r"$\mathbb{E}$[initial belief$]$", "field": "initial_mean"},
}


def _markevery(horizon: int) -> dict[str, np.ndarray]:
    return {
        label: np.unique(np.clip(np.asarray(steps) - 1, 0, horizon - 1))
        for label, steps in LOG_MARKER_STEPS.items()
    }


class _Figure3:
    """Holds the data shared by the three rows."""

    def __init__(self, results: Mapping[str, Experiment1Log]):
        missing = [label for label in AGENT_LABELS if label not in results]
        if missing:
            raise ValueError(f"missing agents: {missing}")
        self.results = results
        first = results[AGENT_LABELS[0]]
        self.probabilities = [float(p) for p in first.probabilities]
        self.forced_steps = int(first.forced_steps)
        self.num_arms = 2
        horizon = np.asarray(first.estimates).shape[0]
        self.log_time_steps = np.arange(1, horizon + 1)
        self.log_markevery = _markevery(horizon)
        # The initial prior mean is the same (0.6) for every method.
        self.prior_mean = np.asarray(first.initial_mean, dtype=float)[0]

    def data(self, metric_name: str, agent_label: str, arm_index: int) -> np.ndarray:
        values = getattr(self.results[agent_label], METRICS[metric_name]["field"])
        return np.asarray(values, dtype=float)[:, arm_index]

    def _band(self, ax, line, metric_name: str, agent_label: str, arm_index: int, *, offset: float = 0.0) -> None:
        """95% confidence interval of the mean, in the color of the line."""

        log, field = self.results[agent_label], METRICS[metric_name]["field"]
        ax.fill_between(
            self.log_time_steps,
            np.asarray(log.ci_low[field], dtype=float)[:, arm_index] + offset,
            np.asarray(log.ci_high[field], dtype=float)[:, arm_index] + offset,
            color=line.get_color(), alpha=CI_ALPHA, lw=0, zorder=1,
        )

    def _reference_lines(self, ax, arm_index: int) -> None:
        steps = self.log_time_steps
        ax.semilogx(
            steps, np.full(len(steps), self.probabilities[arm_index]), alpha=0.5, color="black", ls="--"
        )
        ax.semilogx(steps, np.full(len(steps), self.prior_mean[arm_index]), alpha=0.7, color="grey")

    def plot_metric(self, ax, metric_name: str, arm_index: int):
        """Draw one metric for one arm."""

        xlabel_text = "step"
        handles = []
        labels = []
        steps = self.log_time_steps

        for agent_label in AGENT_LABELS:
            data = self.data(metric_name, agent_label, arm_index)
            log_current_markevery = self.log_markevery[agent_label]
            style = {
                "label": agent_label,
                "marker": LINE_MARKERS[agent_label],
                "markevery": log_current_markevery,
                "alpha": 0.8,
            }

            if metric_name == COUNTS:
                line, = ax.loglog(steps, data + 1, **style)
                ax.set_xlim(xmin=0.6, xmax=16000)
                ymin, ymax = 0.6, 16000
                ax.set_ylim(ymin=ymin, ymax=ymax)
                xlabel_text = "step"

                ax.text(115, 8000, "greedy action selection", va="top", fontsize=IN_GRAPH_FONT_SIZE)
                ax.text(100, 8000, "alternate action selection", va="top", ha="right", fontsize=IN_GRAPH_FONT_SIZE)
                ax.annotate("", xy=[200, 900], xytext=[100, 900], arrowprops=dict(arrowstyle="-|>", facecolor="black"))
                ax.annotate("", xy=[50, 900], xytext=[100, 900], arrowprops=dict(arrowstyle="-|>", facecolor="black"))

            elif metric_name == POSTERIOR:
                line, = ax.semilogx(steps, data, **style)
                ax.set_xlim(xmin=0.6, xmax=16000)
                ymin, ymax = 0.05, 1.0
                ax.set_ylim(ymin=ymin, ymax=ymax)
                xlabel_text = "step"

                if arm_index == 0:
                    ax.text(115, 0.9, "greedy action selection", va="top", fontsize=IN_GRAPH_FONT_SIZE)
                    ax.text(100, 0.9, "alternate action selection", va="top", ha="right", fontsize=IN_GRAPH_FONT_SIZE)
                    ax.annotate("", xy=[200, 0.7], xytext=[100, 0.7], arrowprops=dict(arrowstyle="-|>", facecolor="black"))
                    ax.annotate("", xy=[50, 0.7], xytext=[100, 0.7], arrowprops=dict(arrowstyle="-|>", facecolor="black"))
                    self._reference_lines(ax, arm_index)
                elif arm_index == 1:
                    ax.text(115, 0.125, "greedy action selection", va="bottom", fontsize=IN_GRAPH_FONT_SIZE)
                    ax.text(100, 0.125, "alternate action selection", va="bottom", ha="right", fontsize=IN_GRAPH_FONT_SIZE)
                    ax.annotate("", xy=[200, 0.35], xytext=[100, 0.35], arrowprops=dict(arrowstyle="-|>", facecolor="black"))
                    ax.annotate("", xy=[50, 0.35], xytext=[100, 0.35], arrowprops=dict(arrowstyle="-|>", facecolor="black"))
                    self._reference_lines(ax, arm_index)

            elif metric_name in (ALPHA, BETA):
                line, = ax.loglog(steps, data + 1, **style)
                # A non-positive xmin is ignored on a log axis (as in the paper).
                ax.set_xlim(xmin=-500, xmax=10500)
                ymin, ymax = 0.64, 10000
                ax.set_ylim(ymin=ymin, ymax=ymax)

            else:
                line, = ax.semilogx(steps, data, **style)
                ymin, ymax = 0.5, 0.7
                ax.set_ylim(ymin=ymin, ymax=ymax)

            # The log-scaled panels show value + 1.
            offset = 1.0 if metric_name in (COUNTS, ALPHA, BETA) else 0.0
            self._band(ax, line, metric_name, agent_label, arm_index, offset=offset)
            handles.append(line)
            labels.append(agent_label)

            # End of the forced alternation.
            ax.vlines(self.forced_steps, ymin, ymax, colors="black", alpha=0.3, linewidth=0.5)

        if metric_name not in (ALPHA, BETA):
            ax.set_title(f"Arm {arm_index + 1}", fontsize=GRAPH_TITLE_FONT_SIZE)

        ax.set_ylabel(METRICS[metric_name]["ylabel"], fontsize=Y_LABEL_FONT_SIZE)
        ax.set_xlabel(xlabel_text, fontsize=X_LABEL_FONT_SIZE)
        return handles, labels

    def add_top_note_and_legend(self, fig, axes_top) -> None:
        top_ax = axes_top[0, 0]
        agent_handles = [
            next(line for line in top_ax.get_lines() if line.get_label() == agent_label)
            for agent_label in AGENT_LABELS
        ]
        handles = agent_handles + [
            Line2D([], [], color="black", ls="--", label="Action Exp"),
            Line2D([], [], color="grey", ls="-", label="Initial Belief Exp"),
        ]
        labels = AGENT_LABELS + ["Action Exp", "Initial Belief Exp"]
        fig.legend(
            handles=handles,
            labels=labels,
            loc="upper center",
            bbox_to_anchor=(0.5, 0.9),
            ncol=3,
            fontsize=LEGEND_FONT_SIZE,
        )
        each = self.forced_steps // self.num_arms
        fig.text(
            0.5, 0.99,
            f"Note: Arms 1 and 2 are alternately chosen for {self.forced_steps} steps "
            f"(i.e., {each} steps each).\n"
            f"The reward probabilities for Arms 1 and 2 are {self.probabilities[0]:g} and "
            f"{self.probabilities[1]:g}, respectively.",
            ha="center",
            va="top",
            fontsize=OUT_GRAPH_TEXT_FONT_SIZE,
        )


def save_paper_figures(
    results: Mapping[str, Experiment1Log],
    output_dir: str | Path,
    *,
    usetex: bool | None = None,
) -> list[Path]:
    """Save the three PDFs of Fig. 3 (a)-(c) and return their paths."""

    if usetex is None:
        usetex = latex_available()

    if mpl.__version__ != PAPER_MATPLOTLIB_VERSION:
        warnings.warn(
            f"the paper figure was drawn with matplotlib {PAPER_MATPLOTLIB_VERSION}; "
            f"matplotlib {mpl.__version__} may choose different log-axis tick labels",
            stacklevel=2,
        )
    fig3 = _Figure3(results)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = {key: output_dir / name for key, name in FILE_NAMES.items()}

    if usetex:
        tex = {"text.usetex": True, "text.latex.preamble": r"\usepackage{amssymb}"}
    else:
        tex = {
            "text.usetex": False,
            "font.family": "serif",
            "font.serif": ["cmr10"],
            "mathtext.fontset": "cm",
            "axes.formatter.use_mathtext": True,
        }

    with mpl.rc_context(), plt.style.context(["science", tex]), warnings.catch_warnings():
        # The alpha_0/beta_0 panels set xmin=-500 on a log axis, which matplotlib
        # ignores with a warning; the paper figure relies on that.
        warnings.filterwarnings("ignore", message="Attempt to set non-positive xlim")
        # Top: internal action counts, with the note and the legend.
        fig_top, axes_top = plt.subplots(1, fig3.num_arms, figsize=(8, 3.5), dpi=300, squeeze=False)
        for arm_index in range(fig3.num_arms):
            fig3.plot_metric(axes_top[0, arm_index], COUNTS, arm_index)
        fig3.add_top_note_and_legend(fig_top, axes_top)
        fig_top.subplots_adjust(left=0.07, right=0.99, bottom=0.32, top=0.7, wspace=0.38)
        fig_top.savefig(paths["top"])
        plt.close(fig_top)

        # Middle: posterior mean.
        fig_middle, axes_middle = plt.subplots(1, fig3.num_arms, figsize=(8, 1.8), dpi=300, squeeze=False)
        for arm_index in range(fig3.num_arms):
            fig3.plot_metric(axes_middle[0, arm_index], POSTERIOR, arm_index)
        fig_middle.subplots_adjust(left=0.07, right=0.99, bottom=0.24, top=0.86, wspace=0.38)
        fig_middle.savefig(paths["middle"])
        plt.close(fig_middle)

        # Bottom: six small panels in one row; column 3 is a spacer between the arms.
        bottom_metrics = [ALPHA, BETA, INIT_MEAN]
        fig_bottom = plt.figure(figsize=(8, 1.4), dpi=300)
        gs_bottom = fig_bottom.add_gridspec(1, 7, width_ratios=[1.0, 1.0, 1.0, 0.28, 1.0, 1.0, 1.0], wspace=1.0)
        axes_bottom = [fig_bottom.add_subplot(gs_bottom[0, column]) for column in [0, 1, 2, 4, 5, 6]]
        for arm_index in range(fig3.num_arms):
            for metric_index, metric_name in enumerate(bottom_metrics):
                ax = axes_bottom[arm_index * len(bottom_metrics) + metric_index]
                fig3.plot_metric(ax, metric_name, arm_index)

                # Compact y axes so that the narrow panels do not overlap.
                ax.yaxis.label.set_fontsize(Y_LABEL_FONT_SIZE - 3)
                ax.yaxis.labelpad = 1
                ax.tick_params(axis="y", labelsize=IN_GRAPH_FONT_SIZE - 2, pad=1)

                # One "Arm" title per group (middle panel) and a title for the ratio panel.
                ax.set_title("")
                if metric_index == 1:
                    ax.set_title(f"Arm {arm_index + 1}", fontsize=GRAPH_TITLE_FONT_SIZE, pad=14)
                if metric_index == 2:
                    ax.set_title(r"$\alpha_0/(\alpha_0+\beta_0)$", fontsize=GRAPH_TITLE_FONT_SIZE - 2, pad=10)
        fig_bottom.subplots_adjust(left=0.07, right=0.99, bottom=0.22, top=0.79)
        fig_bottom.savefig(paths["bottom"])
        plt.close(fig_bottom)

    return [paths["top"], paths["middle"], paths["bottom"]]
