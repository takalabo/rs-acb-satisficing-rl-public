"""Shared evaluation metrics (paper Sec. 2.1)."""

from __future__ import annotations

from typing import Sequence

import numpy as np


def optimal_satisfaction_level(probabilities: Sequence[float]) -> float:
    """Return `S_opt = (E[r_1st] + E[r_2nd]) / 2` (paper eq:optimal_satisficing_value)."""

    probabilities = np.asarray(probabilities, dtype=float)
    if probabilities.ndim != 1 or probabilities.size < 2:
        raise ValueError("S_opt requires at least two arms")
    ordered = np.sort(probabilities)
    return float((ordered[-1] + ordered[-2]) / 2.0)


def regret(best_probability: float, chosen_probability: float) -> float:
    """Return one-step pseudo-regret `E[r_1st] - E[r_chosen]` (paper eq:regret_definition)."""

    return float(best_probability - chosen_probability)
