"""Sensitivity check for the native gradient-boosting intervals.

In run_main.py every quantile model is trained for a fixed 500 iterations.
Here the number of iterations of each quantile model is chosen on the
validation engines: the model is trained for 500 iterations, the pinball loss
on the validation windows is computed after every iteration, and the iteration
with the lowest loss is used for prediction.

Everything else (splits, features, settings, seeds) is the same as in
run_main.py. Saves results/raw_quantile_check/{FD}_seed{s}.npz and .json.

Usage: python run_quantile_check.py FD001 0
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

import run_main as RM
from run_main import LEVELS, QUANTS

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results" / "raw_quantile_check"
MAX_ITER = 500


def pinball_loss(y, prediction, q):
    """Mean pinball (quantile) loss of a predicted q-quantile."""
    error = y - prediction
    return float(np.mean(np.maximum(q * error, (q - 1) * error)))


def fit_tuned_quantile(q, d, seed):
    """Train one quantile model and choose its number of iterations on the
    validation windows. Returns the test predictions at the chosen number of
    iterations and at MAX_ITER, the chosen number, and the validation loss at
    the chosen number and at MAX_ITER."""
    model = HistGradientBoostingRegressor(
        loss="quantile",
        quantile=q,
        learning_rate=0.03,
        max_iter=MAX_ITER,
        max_leaf_nodes=31,
        min_samples_leaf=50,
        early_stopping=False,
        random_state=seed,
    ).fit(d.F_fit, d.y_fit)
    val_loss = [pinball_loss(d.y_val, pred, q) for pred in model.staged_predict(d.F_val)]
    best_iter = int(np.argmin(val_loss)) + 1
    test_stages = list(model.staged_predict(d.F_test))
    return (
        test_stages[best_iter - 1],
        test_stages[-1],
        best_iter,
        val_loss[best_iter - 1],
        val_loss[-1],
    )


def main(fd, seed):
    start_time = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    d = RM.prepare_data(fd, seed)

    saved = np.load(ROOT / "results" / "raw" / f"{fd}_seed{seed}.npz")
    columns, columns_fixed, info = [], [], {}
    for q in QUANTS:
        pred, pred_fixed, best_iter, loss_best, loss_500 = fit_tuned_quantile(q, d, seed)
        columns.append(pred)
        columns_fixed.append(pred_fixed)
        info[str(q)] = {
            "iterations": best_iter,
            "val_pinball_best": loss_best,
            "val_pinball_500": loss_500,
        }
    Q = np.stack(columns, 1)
    crossing_rate = float(np.mean(np.any(np.diff(Q, axis=1) < 0, axis=1)))
    Q = np.sort(Q, 1)

    # the models at MAX_ITER must be the quantile models of run_main.py
    Q_fixed = np.sort(np.stack(columns_fixed, 1), 1)
    reproduction = 0.0
    for level in LEVELS:
        lower, upper = RM.quantile_columns(level)
        reproduction = max(
            reproduction,
            float(np.max(np.abs(Q_fixed[:, lower] - saved[f"gbm_native_lo_{level}"]))),
            float(np.max(np.abs(Q_fixed[:, upper] - saved[f"gbm_native_hi_{level}"]))),
        )
    if reproduction > 1e-6:
        raise RuntimeError(f"quantile models do not reproduce run_main.py: {reproduction}")

    out = {"y": d.y_test, "unit": d.test_engines}
    for level in LEVELS:
        lower, upper = RM.quantile_columns(level)
        out[f"gbm_tuned_native_lo_{level}"] = Q[:, lower]
        out[f"gbm_tuned_native_hi_{level}"] = Q[:, upper]
    np.savez_compressed(OUT / f"{fd}_seed{seed}.npz", **out)

    meta = {
        "subset": fd,
        "seed": seed,
        "quantile_models": info,
        "crossing_rate_test": crossing_rate,
        "reproduction_max_abs_diff": reproduction,
        "seconds": time.time() - start_time,
    }
    (OUT / f"{fd}_seed{seed}.json").write_text(json.dumps(meta, indent=1))
    iterations = [v["iterations"] for v in info.values()]
    print(
        f"[{fd} s{seed}] quantile check done {meta['seconds']:.0f}s "
        f"iterations {min(iterations)}-{max(iterations)} crossing {crossing_rate:.2f}",
        flush=True,
    )


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]))
