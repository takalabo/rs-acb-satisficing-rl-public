"""Shared style of the paper figures.

`paper_style()` renders text with LaTeX when a `latex` executable is found
and falls back to matplotlib's mathtext otherwise. `METHOD_STYLES` gives every
Experiment 2 method the same name, color, marker, and line style in Figs. 5
and 6.
"""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
import shutil
from typing import Any, Iterator

import matplotlib as mpl
import matplotlib.pyplot as plt
import scienceplots  # noqa: F401

LEGEND_FONTSIZE = 9
LABEL_FONTSIZE = 10

# opacity of the lines in Figs. 5 and 6, so that overlapping lines stay visible
LINE_ALPHA = 0.7

# method name in the CSV files -> legend label and line style; RS selects the
# same arms as ACB and has its color and marker of Figs. 3 and 4
METHOD_STYLES: dict[str, dict[str, Any]] = {
    "RS": {"label": "RS (ACB)", "color": "#FF9500", "marker": "x"},
    "RS (adjusted)": {"label": r"RS (adjusted $S$)", "color": "#d62728", "marker": "o"},
    "SAT-UCB+": {"label": r"SAT-UCB$^{+}$", "color": "#e377c2", "marker": "s"},
    "Softsatisficing": {"label": "Softsatisficing", "color": "#17becf", "marker": "D"},
    "RS-AA": {"label": "RS-AA", "color": "#2ca02c", "marker": "<"},
    "RS-CBA": {"label": "RS-CBA", "color": "#e5ae67", "marker": "p"},
    "TS": {"label": "TS", "color": "#9467bd", "linestyle": "--"},
    "IMED": {"label": "IMED", "color": "#bcbd22", "linestyle": "-."},
    "UCB1": {"label": "UCB1", "color": "#7f7f7f", "linestyle": ":"},
    "Opt-Greedy": {"label": "Opt-Greedy", "color": "#c49c94", "linestyle": (0, (3, 1, 1, 1))},
}


def latex_available() -> bool:
    return shutil.which("latex") is not None


@contextmanager
def paper_style(usetex: bool | None = None) -> Iterator[None]:
    """Science style with LaTeX text (if available) and readable font sizes."""

    if usetex is None:
        usetex = latex_available()
    rc = {
        "font.size": LABEL_FONTSIZE,
        "axes.labelsize": LABEL_FONTSIZE,
        "axes.titlesize": LABEL_FONTSIZE,
        "legend.fontsize": LEGEND_FONTSIZE,
        "xtick.labelsize": LABEL_FONTSIZE - 1,
        "ytick.labelsize": LABEL_FONTSIZE - 1,
    }
    if usetex:
        rc |= {"text.usetex": True, "text.latex.preamble": r"\usepackage{amsmath}\usepackage{amssymb}"}
        styles = ["science"]
    else:
        rc |= {"text.usetex": False, "mathtext.fontset": "cm"}
        styles = ["science", "no-latex"]
    with mpl.rc_context(), plt.style.context(styles):
        mpl.rcParams.update(rc)
        yield


def save_figure(fig, path: str | Path, **kwargs) -> list[Path]:
    """Save `fig` as `<path>.pdf` and `<path>.png` and close it."""

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    paths = [path.with_suffix(".pdf"), path.with_suffix(".png")]
    for out in paths:
        fig.savefig(out, bbox_inches="tight", **kwargs)
    plt.close(fig)
    return paths
