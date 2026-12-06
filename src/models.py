"""Shared model pieces: window features for the tabular models and the
beta-NLL loss for the LSTM."""
from __future__ import annotations

import numpy as np


def handcrafted(windows: np.ndarray) -> np.ndarray:
    """Summarise each window (n, time, sensors) by four statistics per sensor:
    last value, mean, standard deviation and least-squares slope over time.
    With 14 sensors this gives 56 features."""
    n_steps = windows.shape[1]
    t = np.arange(n_steps, dtype=np.float32)
    t_centred = t - t.mean()
    # least-squares slope of x on t is sum(t_centred * x) / sum(t_centred ** 2)
    slope_weights = t_centred / (t_centred ** 2).sum()
    slope = np.einsum("t,ntf->nf", slope_weights, windows)

    last = windows[:, -1]
    mean = windows.mean(1)
    std = windows.std(1)
    return np.concatenate([last, mean, std, slope], 1)


def beta_nll(mu, logvar, y, beta=0.5):
    """beta-NLL loss (Seitzer et al., 2022).

    With the plain Gaussian NLL a network can lower its loss on hard samples by
    predicting a large variance instead of improving the mean. Weighting each
    sample by variance ** beta (treated as a constant) gives the mean more
    gradient again. beta = 0 is the plain NLL.
    """
    var = logvar.exp()
    nll = 0.5 * (logvar + (y - mu) ** 2 / var)
    if beta > 0:
        nll = nll * var.detach() ** beta
    return nll.mean()
