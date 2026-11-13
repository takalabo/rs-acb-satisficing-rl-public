"""Matplotlib-based plot helpers for Experiment 2 (paper Fig. 4)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import matplotlib.pyplot as plt
import numpy as np
import scienceplots  # noqa: F401

# Style per method prefix, following the paper figure.
_METHOD_STYLES = (
    ("RS S0", {"color": "#e5ae67", "marker": "o"}),
    ("RS S", {"color": "#ff7f0e", "marker": "^"}),
    ("SAT-UCB+", {"color": "#e377c2", "marker": "s"}),
    ("Softsatisficing", {"color": "#17becf", "marker": "D"}),
    ("TS", {"color": "#9467bd", "marker": None}),
)
# Methods whose regret sets the y-range of the S = 1.0 figure; the
# non-adjusting methods grow linearly and are clipped as in the paper.
_S_1_0_YLIM_REFERENCES = ("RS S0", "SAT-UCB+")


def regret_mean_curve(batch_history: Mapping[str, Any]) -> np.ndarray:
    """Return the averaged regret trace as a 1D array."""

    return np.asarray(batch_history.get("regret", []), dtype=float)


def _style(label: str) -> dict[str, Any]:
    for prefix, style in _METHOD_STYLES:
        if label.startswith(prefix):
            return style
    return {"color": "#4c4c4c", "marker": None}


def _plot_regret(
    series_map: Mapping[str, np.ndarray],
    *,
    output_path: Path,
    ylim_references: tuple[str, ...] = (),
) -> Path | None:
    series_map = {label: values for label, values in series_map.items() if values.size > 0}
    if not series_map:
        return None

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with plt.style.context(["science", "no-latex"]):
        fig, ax = plt.subplots(figsize=(6.4, 4.8), dpi=300)
        for label, values in series_map.items():
            style = _style(label)
            steps = np.arange(1, values.size + 1)
            ax.plot(
                steps,
                values,
                label=label,
                color=style["color"],
                marker=style["marker"],
                markevery=max(1, values.size // 15),
                linewidth=1.8,
            )

        reference_max = [
            float(values.max())
            for label, values in series_map.items()
            if any(label.startswith(prefix) for prefix in ylim_references)
        ]
        if reference_max:
            ax.set_ylim(bottom=None, top=1.15 * max(reference_max))

        ax.set_xlabel("step")
        ax.set_ylabel("regret")
        ax.legend(frameon=False)
        fig.tight_layout()
        fig.savefig(output_path, format="png", bbox_inches="tight")
        plt.close(fig)
    return output_path


def save_experiment2_figures(
    cases: Mapping[str, Mapping[str, Any]],
    output_dir: str | Path,
) -> list[Path]:
    """Save the paper-facing Experiment 2 regret figures as PNG files.

    `cases` maps a case key (`s_opt`, `s_1_0`) to `{legend label: BatchResult}`.
    """

    output_dir = Path(output_dir)
    saved_paths: list[Path] = []
    for case_key, batches in cases.items():
        series = {label: regret_mean_curve(batch.history) for label, batch in batches.items()}
        path = _plot_regret(
            series,
            output_path=output_dir / f"exp2_{case_key}_regret.png",
            ylim_references=_S_1_0_YLIM_REFERENCES if case_key == "s_1_0" else (),
        )
        if path is not None:
            saved_paths.append(path)
    return saved_paths
