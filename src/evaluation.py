"""Shared settings and metric helpers for the analysis scripts.

Everything that turns saved predictions into intervals and metrics is defined
here once, so that all scripts evaluate the models in the same way.
"""

from __future__ import annotations

import numpy as np

LEVELS = [0.50, 0.60, 0.70, 0.80, 0.90, 0.95]  # nominal interval levels
HIGH = [0.80, 0.90, 0.95]  # levels used in hypotheses H2 and H3
MODELS = ["ridge", "gbm", "lstm"]
SUBSETS = ["FD001", "FD004"]
CAP = 125.0  # RUL cap in cycles
BANDS = [(0, 40), (40, 80), (80, 125)]  # bands of true (capped) RUL


def clip_to_range(x):
    """Limit predictions or interval bounds to the possible RUL range [0, CAP]."""
    return np.clip(x, 0, CAP)


def interval_bounds(run, model, method, level):
    """Unclipped lower and upper bound of one interval type on the test engines.

    `run` is the content of one results/raw/*.npz file.
    method "native": the bounds saved by the model itself.
    method "conformal": point prediction plus/minus the conformal half-width.
    """
    if method == "native":
        return run[f"{model}_native_lo_{level}"], run[f"{model}_native_hi_{level}"]
    half_width = float(run[f"{model}_cq_{level}"])
    point = run[f"{model}_point"]
    return point - half_width, point + half_width


def band_mask(y, low, high):
    """Engines whose true RUL lies in (low, high]; the first band includes 0."""
    if low > 0:
        return (y > low) & (y <= high)
    return y <= high


def interval_score(lo, hi, y, alpha):
    """Interval score (Gneiting & Raftery, 2007): width plus a penalty of
    2 / alpha times the distance by which the true value lies outside."""
    return (hi - lo) + (2 / alpha) * (lo - y) * (y < lo) + (2 / alpha) * (y - hi) * (y > hi)


def nasa_score(pred, y):
    """Mean NASA scoring function; late predictions are penalised more than early ones."""
    d = pred - y
    return float(np.mean(np.where(d < 0, np.exp(-d / 13) - 1, np.exp(d / 10) - 1)))
