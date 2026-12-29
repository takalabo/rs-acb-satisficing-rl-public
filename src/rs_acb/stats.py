"""Bootstrap confidence intervals of the mean (used by every figure).

The 95% CI is the percentile bootstrap: the simulations are resampled with
replacement `num_resamples` times (default 10,000), the mean is computed for
each resample, and the 2.5% and 97.5% quantiles of these means are the CI
bounds. For curves, whole simulations are resampled, so one resample uses the
same simulations at every step.
"""

from __future__ import annotations

import numpy as np

NUM_RESAMPLES = 10_000
CONFIDENCE = 0.95
SEED = 0
# Resamples per block, to keep the (block x simulations) weight matrix small.
_BLOCK = 1_000
# Values per block of `bootstrap_trace_ci`, to bound the memory of the resampled means.
_TRACE_BLOCK = 1_000


def bootstrap_mean_ci(
    values: np.ndarray,
    *,
    num_resamples: int = NUM_RESAMPLES,
    confidence: float = CONFIDENCE,
    seed: int = SEED,
) -> tuple[np.ndarray, np.ndarray]:
    """Percentile-bootstrap CI of the mean over axis 0.

    `values` has shape `(num_simulations,)` or `(num_simulations, num_steps)`.
    Returns `(low, high)` with the shape of one simulation (a float array of
    shape `()` for 1-D input). With fewer than two simulations both bounds are
    the mean.
    """

    values = np.asarray(values, dtype=float)
    n = values.shape[0]
    flat = values.reshape(n, -1)
    if n < 2:
        mean = flat.mean(axis=0).reshape(values.shape[1:])
        return mean, mean.copy()
    rng = np.random.default_rng(seed)
    means = np.empty((num_resamples, flat.shape[1]))
    for start in range(0, num_resamples, _BLOCK):
        size = min(_BLOCK, num_resamples - start)
        # Each row counts how often each simulation is drawn in one resample.
        counts = rng.multinomial(n, np.full(n, 1.0 / n), size=size).astype(float)
        means[start:start + size] = counts @ flat / n
    alpha = (1.0 - confidence) / 2.0
    low, high = np.quantile(means, [alpha, 1.0 - alpha], axis=0)
    return low.reshape(values.shape[1:]), high.reshape(values.shape[1:])


def bootstrap_trace_ci(values: np.ndarray, **options) -> tuple[np.ndarray, np.ndarray]:
    """`bootstrap_mean_ci` for long traces of shape `(num_simulations, ...)`.

    Works through the values in blocks. Every block uses the same seed, hence
    the same resampled simulations. Values that are equal in all simulations
    have an interval of width zero and are not resampled.
    """

    values = np.asarray(values, dtype=float)
    flat = values.reshape(values.shape[0], -1)
    low = flat[0].copy()
    high = flat[0].copy()
    varying = np.flatnonzero(np.any(flat != flat[0], axis=0))
    for start in range(0, varying.size, _TRACE_BLOCK):
        block = varying[start:start + _TRACE_BLOCK]
        low[block], high[block] = bootstrap_mean_ci(flat[:, block], **options)
    return low.reshape(values.shape[1:]), high.reshape(values.shape[1:])
