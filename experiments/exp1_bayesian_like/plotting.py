"""Plot helpers for Experiment 1."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Mapping

import matplotlib.pyplot as plt
from matplotlib import gridspec as mpl_gridspec
import numpy as np
import scienceplots  # noqa: F401

if TYPE_CHECKING:
    from .run import Experiment1Log


AGENT_ORDER = [
    "Standard-Bayes",
    "Forgetful-Bayes",
    "Attention-competitive-Bayes",
    "FQL",
]

AGENT_STYLES = {
    "Standard-Bayes": {"color": "#1f77b4", "linestyle": "-", "zorder": 4},
    "Forgetful-Bayes": {"color": "#ff7f0e", "linestyle": "--", "zorder": 3},
    "Attention-competitive-Bayes": {"color": "#2ca02c", "linestyle": "-.", "zorder": 5},
    "FQL": {"color": "#d62728", "linestyle": ":", "zorder": 2},
}


def _as_array(values: np.ndarray) -> np.ndarray:
    return np.asarray(values, dtype=float)


def _linear_xlim(time_steps: np.ndarray) -> tuple[float, float]:
    max_step = int(time_steps[-1])
    margin = max(10, int(max_step * 0.05))
    return 0.0, float(max_step + margin)


def _log_xlim(time_steps: np.ndarray) -> tuple[float, float]:
    max_step = int(time_steps[-1])
    return 0.8, float(max_step)


def save_experiment1_figure(
    results: Mapping[str, Experiment1Log],
    output_dir: str | Path,
) -> Path:
    """Save the Experiment 1 multi-panel figure."""

    if not results:
        raise ValueError("results must not be empty")

    first_log = next(iter(results.values()))
    num_arms = min(2, len(first_log.probabilities))
    if num_arms < 2:
        raise ValueError("Experiment 1 plotting requires at least two arms")

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "exp1_bayesian_like_internal_dynamics.png"

    time_steps = np.arange(1, first_log.estimates.shape[0] + 1, dtype=int)
    linear_xlim = _linear_xlim(time_steps)
    log_xlim = _log_xlim(time_steps)

    with plt.style.context(["science", "no-latex"]):
        fig = plt.figure(figsize=(18, 9), dpi=300)
        gs = mpl_gridspec.GridSpec(
            3,
            7,
            figure=fig,
            width_ratios=[0.45, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
        )

        # Left-side row labels.
        row_labels = [
            "Memory\nPersistence",
            "Belief\nRelaxation",
            "Initial Belief\nVariability",
        ]
        for row_index, label in enumerate(row_labels):
            ax = fig.add_subplot(gs[row_index, 0])
            ax.axis("off")
            ax.text(
                0.5,
                0.5,
                label,
                rotation=90,
                ha="center",
                va="center",
                fontsize=14,
                fontweight="bold",
            )

        axes: list[list[plt.Axes]] = [[] for _ in range(num_arms)]
        for arm_index in range(num_arms):
            col_offset = 1 + arm_index * 3
            axes[arm_index].append(fig.add_subplot(gs[0, col_offset : col_offset + 3]))
            axes[arm_index].append(fig.add_subplot(gs[1, col_offset : col_offset + 3]))
            axes[arm_index].append(fig.add_subplot(gs[2, col_offset]))
            axes[arm_index].append(fig.add_subplot(gs[2, col_offset + 1]))
            axes[arm_index].append(fig.add_subplot(gs[2, col_offset + 2]))

        legend_handles = []
        legend_labels = []
        init_mean_handle = None
        true_reward_handle = None

        for arm_index in range(num_arms):
            action_count_ax, posterior_mean_ax, alpha_ax, beta_ax, init_mean_ax = axes[arm_index]

            for agent_label in AGENT_ORDER:
                log = results[agent_label]
                style = AGENT_STYLES[agent_label]

                action_counts = _as_array(log.internal_counts)[:, arm_index]
                posterior_mean = _as_array(log.estimates)[:, arm_index]
                init_alpha = _as_array(log.initial_alpha)[:, arm_index]
                init_beta = _as_array(log.initial_beta)[:, arm_index]
                init_mean = _as_array(log.initial_mean)[:, arm_index]

                action_line, = action_count_ax.loglog(
                    time_steps,
                    action_counts + 1.0,
                    label=agent_label,
                    linewidth=1.8,
                    color=style["color"],
                    linestyle=style["linestyle"],
                    zorder=style["zorder"],
                )
                posterior_mean_ax.semilogx(
                    time_steps,
                    posterior_mean,
                    label=agent_label,
                    linewidth=1.8,
                    color=style["color"],
                    linestyle=style["linestyle"],
                    zorder=style["zorder"],
                )
                alpha_ax.semilogy(
                    time_steps,
                    init_alpha + 1.0,
                    label=agent_label,
                    linewidth=1.6,
                    color=style["color"],
                    linestyle=style["linestyle"],
                    zorder=style["zorder"],
                )
                beta_ax.semilogy(
                    time_steps,
                    init_beta + 1.0,
                    label=agent_label,
                    linewidth=1.6,
                    color=style["color"],
                    linestyle=style["linestyle"],
                    zorder=style["zorder"],
                )
                init_mean_ax.plot(
                    time_steps,
                    init_mean,
                    label=agent_label,
                    linewidth=1.6,
                    color=style["color"],
                    linestyle=style["linestyle"],
                    zorder=style["zorder"],
                )

                if arm_index == 0:
                    legend_handles.append(action_line)
                    legend_labels.append(agent_label)

            true_reward = first_log.probabilities[arm_index]
            initial_prior_mean = _as_array(first_log.initial_mean)[0, arm_index]

            init_mean_handle = posterior_mean_ax.semilogx(
                time_steps,
                np.full_like(time_steps, initial_prior_mean, dtype=float),
                color="gray",
                linewidth=1.8,
                linestyle="-",
                label="Initial Belief Exp",
            )[0]
            true_reward_handle = posterior_mean_ax.semilogx(
                time_steps,
                np.full_like(time_steps, true_reward, dtype=float),
                color="black",
                linewidth=1.4,
                linestyle="--",
                alpha=0.7,
                label="Action Exp",
            )[0]

            for ax in [action_count_ax, posterior_mean_ax, alpha_ax, beta_ax, init_mean_ax]:
                ax.axvline(first_log.forced_steps, color="black", alpha=0.3, linewidth=0.8)

            action_count_ax.set_xlim(*log_xlim)
            action_count_ax.set_ylim(0.6, max(16000, np.max(action_count_ax.get_ylim())))
            posterior_mean_ax.set_xlim(*log_xlim)
            posterior_mean_ax.set_ylim(0.05, 1.0)
            alpha_ax.set_xlim(*linear_xlim)
            alpha_ax.set_ylim(0.64, max(10000, np.max(alpha_ax.get_ylim())))
            beta_ax.set_xlim(*linear_xlim)
            beta_ax.set_ylim(0.64, max(10000, np.max(beta_ax.get_ylim())))
            init_mean_ax.set_xlim(*linear_xlim)
            init_mean_ax.set_ylim(0.5, 0.7)

            action_count_ax.set_title(f"Internal Action Counts - Arm {arm_index + 1}", fontsize=12)
            posterior_mean_ax.set_title(f"Posterior Mean - Arm {arm_index + 1}", fontsize=12)
            alpha_ax.set_title(rf"Initial Belief ($\alpha_0$) - Arm {arm_index + 1}", fontsize=12)
            beta_ax.set_title(rf"Initial Belief ($\beta_0$) - Arm {arm_index + 1}", fontsize=12)
            init_mean_ax.set_title(rf"Initial Belief Exp - Arm {arm_index + 1}", fontsize=12)

            action_count_ax.set_ylabel("Internal Count\n(Log)")
            posterior_mean_ax.set_ylabel("Posterior Mean")
            alpha_ax.set_ylabel(r"Initial Belief" + "\n" + r"($\alpha_0$, Log)")
            beta_ax.set_ylabel(r"Initial Belief" + "\n" + r"($\beta_0$, Log)")
            init_mean_ax.set_ylabel(r"Initial Belief Exp" + "\n" + r"($\alpha_0 / (\alpha_0 + \beta_0)$)")

            action_count_ax.set_xlabel("Time Step (Log Scale)")
            posterior_mean_ax.set_xlabel("Time Step (Log Scale)")
            alpha_ax.set_xlabel("Time Step")
            beta_ax.set_xlabel("Time Step")
            init_mean_ax.set_xlabel("Time Step")

        legend_handles.extend([true_reward_handle, init_mean_handle])
        legend_labels.extend(["Action Exp", "Initial Belief Exp"])
        fig.legend(
            legend_handles,
            legend_labels,
            loc="upper center",
            bbox_to_anchor=(0.5, 0.995),
            ncol=6,
            fontsize=11,
            frameon=True,
        )
        fig.text(
            0.5,
            0.93,
            f"Note: Arms 1 and 2 are alternately chosen for {first_log.forced_steps} steps. "
            f"The reward probabilities for arms 1 and 2 are {first_log.probabilities[0]} and "
            f"{first_log.probabilities[1]}, respectively.",
            ha="center",
            va="top",
            fontsize=11,
        )
        fig.tight_layout(rect=[0.0, 0.02, 1.0, 0.90])
        fig.savefig(output_path, format="png", bbox_inches="tight")
        plt.close(fig)

    return output_path
