"""C-MAPSS data: loading, per-regime normalisation and windowing.

Rules followed everywhere:
  * all splits are by engine, never by window;
  * normalisation statistics come from the training and validation engines only.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from pathlib import Path

RAW = Path(__file__).resolve().parents[1] / "data_raw"
COLS = ["unit", "cycle", "s1", "s2", "s3"] + [f"x{i}" for i in range(1, 22)]
# 14 informative sensors used throughout the C-MAPSS literature
SENSORS = [f"x{i}" for i in (2, 3, 4, 7, 8, 9, 11, 12, 13, 14, 15, 17, 20, 21)]
ALTITUDES = np.array([0.0, 10.0, 20.0, 25.0, 35.0, 42.0])  # kft, one per regime
RUL_CAP = 125
WINDOW = 30


def load(fd: str, split: str) -> pd.DataFrame:
    """Read one subset ("FD001", ...) and add the operating regime and the RUL.
    For the test split the RUL at the last cycle comes from the official RUL file."""
    df = pd.read_csv(RAW / f"{split}_{fd}.txt", sep=r"\s+", header=None, names=COLS)
    df["regime"] = np.abs(df["s1"].values[:, None] - ALTITUDES[None, :]).argmin(1)
    if split == "train":
        eol = df.groupby("unit")["cycle"].transform("max")
        df["rul"] = eol - df["cycle"]
    else:
        rul = pd.read_csv(RAW / f"RUL_{fd}.txt", header=None)[0].values
        eol = df.groupby("unit")["cycle"].transform("max")
        df["rul"] = (eol - df["cycle"]) + rul[df["unit"].values - 1]
    df["rul_capped"] = df["rul"].clip(upper=RUL_CAP)
    return df


def regime_stats(df: pd.DataFrame) -> dict:
    """Mean and standard deviation of every sensor within each operating regime."""
    g = df.groupby("regime")[SENSORS]
    mu, sd = g.mean(), g.std().replace(0, 1.0).fillna(1.0)
    return {r: (mu.loc[r].values, sd.loc[r].values) for r in mu.index}


def normalise(df: pd.DataFrame, stats: dict) -> np.ndarray:
    """z-score every sensor within its operating regime, using the given
    per-regime means and standard deviations."""
    X = df[SENSORS].values.astype(np.float32).copy()
    regimes = df["regime"].values
    for r in np.unique(regimes):
        if r not in stats:
            raise ValueError(f"No statistics for regime {r}")
        mu, sd = stats[r]
        rows = regimes == r
        X[rows] = (X[rows] - mu) / sd
    return X


def windows(df: pd.DataFrame, X: np.ndarray, last_only: bool = False):
    """Sliding windows of WINDOW cycles per engine. Engines shorter than WINDOW
    are padded at the start by repeating their first observation.
    With last_only=True only the last window of each engine is returned (test set).
    Returns (windows, capped RUL, uncapped RUL, engine id) for every window."""
    xs, yc, yr, us = [], [], [], []
    for u, idx in df.groupby("unit").indices.items():
        xu = X[idx]
        if len(xu) < WINDOW:
            xu = np.vstack([np.repeat(xu[:1], WINDOW - len(xu), 0), xu])
            pad = WINDOW - len(idx)
        else:
            pad = 0
        rc = df["rul_capped"].values[idx]
        rr = df["rul"].values[idx]
        ends = [len(xu)] if last_only else range(WINDOW, len(xu) + 1)
        for e in ends:
            xs.append(xu[e - WINDOW : e])
            j = e - 1 - pad  # index into the original (unpadded) rows
            yc.append(rc[j])
            yr.append(rr[j])
            us.append(u)
    return (
        np.stack(xs).astype(np.float32),
        np.array(yc, np.float32),
        np.array(yr, np.float32),
        np.array(us),
    )
