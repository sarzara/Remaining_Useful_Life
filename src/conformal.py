"""Engine-weighted split conformal prediction.

In C-MAPSS the windows of one engine are strongly dependent, so the exchangeable
unit is the engine, not the window (Dunn, Wasserman & Ramdas, 2023). Every
calibration engine therefore gets the same total weight of 1, shared equally
among its windows.

Caveat: the weighting targets a test point drawn uniformly from the windows of a
new engine. The official test set has one truncated window per engine, which is
a slightly different distribution, so coverage there is approximate.
"""

from __future__ import annotations

import numpy as np


def unit_weights(units: np.ndarray) -> np.ndarray:
    """Weight of each window so that every engine has total weight 1."""
    _, engine_index, windows_per_engine = np.unique(units, return_inverse=True, return_counts=True)
    return 1.0 / windows_per_engine[engine_index]


def conformal_quantile(
    scores: np.ndarray, weights: np.ndarray, level: float, test_weight: float = 1.0
) -> float:
    """Weighted conformal quantile of the calibration scores at the given level.

    The test engine is added as one extra point at +infinity with weight
    `test_weight`. This is the finite-sample correction: with n engines the
    quantile is taken at level * (n + 1) / n of the calibration weights.
    If there are too few engines for the requested level, the correct answer is
    an infinite interval, and np.inf is returned.
    """
    order = np.argsort(scores)
    sorted_scores = scores[order]
    cumulative = np.cumsum(weights[order])
    total = cumulative[-1] + test_weight
    cumulative = cumulative / total

    # first position where the cumulative weight reaches the level
    position = int((cumulative < level - 1e-12).sum())
    if position == len(sorted_scores):
        return float(np.inf)  # the quantile falls on the +infinity point
    return float(sorted_scores[position])
