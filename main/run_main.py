"""Main experiment. One call = one (subset, seed).

Trains Ridge, gradient boosting and an LSTM, and saves for the official test set
(last window per engine): the point predictions, the native interval bounds at
every nominal level, and the split-conformal half-width for every level.
No metric is computed here; see analyze_main.py.

Usage: python run_main.py FD001 0
"""

from __future__ import annotations

import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import lightgbm as lgb
import numpy as np
import torch
import torch.nn as nn
from scipy.stats import norm
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import conformal  # noqa: E402
from data import RUL_CAP, load, normalise, regime_stats, windows  # noqa: E402
from evaluation import LEVELS  # noqa: E402
from models import beta_nll, handcrafted  # noqa: E402

torch.set_num_threads(2)
# quantile levels needed for the six central intervals (0.25/0.75 for 50%, ..., 0.025/0.975 for 95%)
QUANTS = [0.025, 0.05, 0.10, 0.15, 0.20, 0.25, 0.75, 0.80, 0.85, 0.90, 0.95, 0.975]
OUT = Path(__file__).resolve().parent / "results" / "raw"
SCALE = float(RUL_CAP)  # the LSTM is trained on RUL / 125


# ---------------------------------------------------------------- data
def split_engines(units, seed):
    """Shuffle the engines and split them: 70% for model development (of which
    15% validation, the rest fitting) and 30% for calibration."""
    rng = np.random.default_rng(seed)
    engines = rng.permutation(np.unique(units))
    n_develop = int(round(0.70 * len(engines)))
    develop, cal = engines[:n_develop], engines[n_develop:]
    n_val = max(3, int(round(0.15 * len(develop))))
    val, fit = develop[:n_val], develop[n_val:]
    assert not (set(fit) & set(val)) and not (set(develop) & set(cal))
    return fit, val, cal


@dataclass
class Data:
    """Windows (X), window features (F) and capped RUL targets (y) of one run."""

    fit_engines: np.ndarray
    val_engines: np.ndarray
    cal_engines: np.ndarray
    X_fit: np.ndarray
    y_fit: np.ndarray
    X_val: np.ndarray
    y_val: np.ndarray
    X_cal: np.ndarray
    y_cal: np.ndarray
    engine_of_cal_window: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    y_test_uncapped: np.ndarray
    test_engines: np.ndarray
    F_fit: np.ndarray
    F_val: np.ndarray
    F_cal: np.ndarray
    F_test: np.ndarray


def prepare_data(fd, seed):
    """Load one subset, split the training engines and build windows and features."""
    train, test = load(fd, "train"), load(fd, "test")
    fit_engines, val_engines, cal_engines = split_engines(train.unit.values, seed)
    # normalisation statistics from the fitting and validation engines only
    stats = regime_stats(train[train.unit.isin(np.r_[fit_engines, val_engines])])
    sensors_train = normalise(train, stats)
    sensors_test = normalise(test, stats)

    def windows_of(engines):
        rows = train.unit.isin(engines).values
        return windows(train[rows].reset_index(drop=True), sensors_train[rows])

    X_fit, y_fit, _, _ = windows_of(fit_engines)
    X_val, y_val, _, _ = windows_of(val_engines)
    X_cal, y_cal, _, engine_of_cal_window = windows_of(cal_engines)
    X_test, y_test, y_test_uncapped, test_engines = windows(test, sensors_test, last_only=True)
    F_fit, F_val, F_cal, F_test = map(handcrafted, (X_fit, X_val, X_cal, X_test))
    return Data(
        fit_engines,
        val_engines,
        cal_engines,
        X_fit,
        y_fit,
        X_val,
        y_val,
        X_cal,
        y_cal,
        engine_of_cal_window,
        X_test,
        y_test,
        y_test_uncapped,
        test_engines,
        F_fit,
        F_val,
        F_cal,
        F_test,
    )


# ---------------------------------------------------------------- LSTM
class LSTMNet(nn.Module):
    """Two-layer LSTM; the last hidden state goes through a dense layer and then
    into two outputs: the mean and the log-variance of the RUL (scaled by 125)."""

    def __init__(self, n_feat, hidden=32, p=0.1):
        super().__init__()
        self.lstm = nn.LSTM(n_feat, hidden, num_layers=2, batch_first=True, dropout=p)
        self.head = nn.Sequential(nn.Linear(hidden, 32), nn.ReLU())
        self.mu, self.logvar = nn.Linear(32, 1), nn.Linear(32, 1)

    def forward(self, x):
        h, _ = self.lstm(x)
        z = self.head(h[:, -1])
        # the log-variance is limited to [-10, 6] for numerical stability
        return self.mu(z).squeeze(-1), self.logvar(z).squeeze(-1).clamp(-10, 6)


def train_lstm(X_fit, y_fit, X_val, y_val, seed, max_epochs=60, patience=8, batch_size=256):
    """Train with the beta-NLL loss; keep the weights of the best validation epoch."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    net = LSTMNet(X_fit.shape[-1])
    optimiser = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-4)
    X_tensor, y_tensor = torch.from_numpy(X_fit), torch.from_numpy(y_fit / SCALE)
    shuffle_rng = torch.Generator().manual_seed(seed)
    best_nll, best_state, epochs_without_gain, epoch = np.inf, None, 0, 0
    for epoch in range(max_epochs):
        net.train()
        order = torch.randperm(len(X_tensor), generator=shuffle_rng)
        for start in range(0, len(order), batch_size):
            batch = order[start : start + batch_size]
            mu, logvar = net(X_tensor[batch])
            loss = beta_nll(mu, logvar, y_tensor[batch], 0.5)
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
        # early stopping on the Gaussian NLL of the validation engines
        mu, var = predict_lstm(net, X_val)
        nll = float(np.mean(0.5 * np.log(2 * np.pi * var) + 0.5 * (y_val - mu) ** 2 / var))
        if nll < best_nll - 1e-4:
            best_nll, epochs_without_gain = nll, 0
            best_state = {k: v.clone() for k, v in net.state_dict().items()}
        else:
            epochs_without_gain += 1
            if epochs_without_gain >= patience:
                break
    net.load_state_dict(best_state)
    return net, {"val_nll": best_nll, "epochs": epoch + 1}


@torch.no_grad()
def predict_lstm(net, X, batch_size=4096):
    """Predicted mean and variance in cycles."""
    net.eval()
    means, variances = [], []
    for start in range(0, len(X), batch_size):
        mu, logvar = net(torch.from_numpy(X[start : start + batch_size]))
        means.append(mu.numpy() * SCALE)  # back to cycles
        variances.append(logvar.exp().numpy() * SCALE**2)
    return np.concatenate(means), np.concatenate(variances)


# ---------------------------------------------------------------- Ridge
def fit_ridge(F_fit, y_fit, F_val, y_val):
    """Ridge on standardised features. The penalty is chosen by validation MSE;
    sigma, used for the native Gaussian interval, is the validation RMSE.
    Returns the prediction function and the chosen settings."""
    scaler = StandardScaler().fit(F_fit)
    best = None
    for alpha in (0.01, 0.1, 1, 10, 100, 1000):
        model = Ridge(alpha=alpha).fit(scaler.transform(F_fit), y_fit)
        mse = float(np.mean((model.predict(scaler.transform(F_val)) - y_val) ** 2))
        if best is None or mse < best[0]:
            best = (mse, alpha, model)
    mse, alpha, model = best

    def predict(F):
        return model.predict(scaler.transform(F))

    return predict, {"alpha": alpha, "sigma": float(np.sqrt(mse))}


# ---------------------------------------------------------------- gradient boosting
def fit_gbm(F_fit, y_fit, F_val, y_val, seed):
    """Point model (LightGBM, squared error, early stopping on the validation
    engines) and one quantile model per level in QUANTS.

    The quantile models use scikit-learn's histogram gradient boosting. With
    LightGBM's quantile objective the models for q >= 0.75 stay at a constant
    125 for every input: boosting starts from the q-quantile of the labels,
    which is the cap (about 30% of the labels are 125), and early stopping ends
    the training before the model moves away. The settings follow the point
    model where they translate (learning rate 0.03, 31 leaves, at least 50
    samples per leaf), with a fixed 500 iterations.
    """
    point_model = lgb.LGBMRegressor(
        objective="l2",
        n_estimators=2000,
        learning_rate=0.03,
        num_leaves=31,
        min_child_samples=50,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        random_state=seed,
        verbose=-1,
        n_jobs=2,
    ).fit(
        F_fit,
        y_fit,
        eval_set=[(F_val, y_val)],
        callbacks=[lgb.early_stopping(50, verbose=False)],
    )
    quantile_models = {
        q: HistGradientBoostingRegressor(
            loss="quantile",
            quantile=q,
            learning_rate=0.03,
            max_iter=500,
            max_leaf_nodes=31,
            min_samples_leaf=50,
            early_stopping=False,
            random_state=seed,
        ).fit(F_fit, y_fit)
        for q in QUANTS
    }
    info = {
        "trees_point": int(point_model.best_iteration_),
        "quantile_impl": "sklearn HistGradientBoosting, 500 iter",
    }
    return point_model, quantile_models, info


def predict_quantiles(quantile_models, F):
    """Predicted quantiles, one column per level in QUANTS, sorted in every row
    so that they cannot cross. Also returns the share of rows in which the
    raw predictions did cross."""
    Q = np.stack([quantile_models[q].predict(F) for q in QUANTS], 1)
    crossing_rate = float(np.mean(np.any(np.diff(Q, axis=1) < 0, axis=1)))
    return np.sort(Q, 1), crossing_rate


def quantile_columns(level):
    """Column indices in QUANTS of the lower and upper bound of a central
    interval, e.g. the 0.05 and 0.95 quantiles for level 0.90."""
    lower = QUANTS.index(round((1 - level) / 2, 3))
    upper = QUANTS.index(round((1 + level) / 2, 3))
    return lower, upper


# ---------------------------------------------------------------- intervals
def gaussian_intervals(mean, sd):
    """Central Gaussian intervals mean +/- z * sd for every nominal level."""
    intervals = {}
    for level in LEVELS:
        z = norm.ppf(0.5 + level / 2)  # e.g. 1.645 for level 0.90
        intervals[level] = (mean - z * sd, mean + z * sd)
    return intervals


def conformal_q(pred_cal, y_cal, engine_of_cal_window, level):
    """Half-width of the split-conformal interval: the engine-weighted quantile of
    the absolute residuals on the calibration engines, with the finite-sample
    correction (infinite when there are too few engines for the level)."""
    residuals = np.abs(y_cal - pred_cal)
    weights = conformal.unit_weights(engine_of_cal_window)
    return conformal.conformal_quantile(residuals, weights, level)


# ---------------------------------------------------------------- main
def main(fd, seed):
    start_time = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    d = prepare_data(fd, seed)

    out = {"y": d.y_test, "y_raw": d.y_test_uncapped, "unit": d.test_engines}
    meta = {
        "subset": fd,
        "seed": seed,
        "n_fit": len(d.fit_engines),
        "n_val": len(d.val_engines),
        "n_cal": len(d.cal_engines),
        "cal_units": d.cal_engines.tolist(),
        "levels": LEVELS,
    }

    def store(model, point_test, point_cal, native):
        """Save the point prediction, the native bounds (dict level -> (lo, hi))
        and the conformal half-width of one model."""
        out[f"{model}_point"] = point_test
        for level in LEVELS:
            lo, hi = native[level]
            out[f"{model}_native_lo_{level}"], out[f"{model}_native_hi_{level}"] = lo, hi
            out[f"{model}_cq_{level}"] = np.array(
                conformal_q(point_cal, d.y_cal, d.engine_of_cal_window, level)
            )
        out[f"{model}_cal_point"] = point_cal

    # Ridge: Gaussian interval with a constant sigma
    ridge_predict, ridge_info = fit_ridge(d.F_fit, d.y_fit, d.F_val, d.y_val)
    ridge_test = ridge_predict(d.F_test)
    store(
        "ridge",
        ridge_test,
        ridge_predict(d.F_cal),
        gaussian_intervals(ridge_test, ridge_info["sigma"]),
    )
    meta["ridge"] = ridge_info

    # gradient boosting: interval between two predicted quantiles
    gbm_point, gbm_quantiles, gbm_info = fit_gbm(d.F_fit, d.y_fit, d.F_val, d.y_val, seed)
    Q_test, crossing_test = predict_quantiles(gbm_quantiles, d.F_test)
    native = {}
    for level in LEVELS:
        lower, upper = quantile_columns(level)
        native[level] = (Q_test[:, lower], Q_test[:, upper])
    store("gbm", gbm_point.predict(d.F_test), gbm_point.predict(d.F_cal), native)
    meta["gbm"] = gbm_info

    # LSTM: Gaussian interval with a predicted variance
    net, lstm_info = train_lstm(d.X_fit, d.y_fit, d.X_val, d.y_val, seed=1000 + seed)
    lstm_test, lstm_var_test = predict_lstm(net, d.X_test)
    lstm_cal, _ = predict_lstm(net, d.X_cal)
    lstm_sd_test = np.sqrt(lstm_var_test)
    store("lstm", lstm_test, lstm_cal, gaussian_intervals(lstm_test, lstm_sd_test))
    out["lstm_sd"] = lstm_sd_test
    meta["lstm"] = lstm_info

    # point error and native coverage on the validation windows (reported only;
    # not used to choose anything)
    ridge_val = ridge_predict(d.F_val)
    gbm_val = gbm_point.predict(d.F_val)
    Q_val, crossing_val = predict_quantiles(gbm_quantiles, d.F_val)
    lstm_val, lstm_var_val = predict_lstm(net, d.X_val)
    gbm_info["crossing_rate"] = [crossing_test, crossing_val]
    meta["val_rmse"] = {
        "ridge": float(np.sqrt(np.mean((ridge_val - d.y_val) ** 2))),
        "gbm": float(np.sqrt(np.mean((gbm_val - d.y_val) ** 2))),
        "lstm": float(np.sqrt(np.mean((lstm_val - d.y_val) ** 2))),
    }
    val_coverage = {}
    for level in LEVELS:
        z = norm.ppf(0.5 + level / 2)
        lower, upper = quantile_columns(level)
        val_coverage[str(level)] = {
            "ridge": float(np.mean(np.abs(d.y_val - ridge_val) <= z * ridge_info["sigma"])),
            "gbm": float(np.mean((d.y_val >= Q_val[:, lower]) & (d.y_val <= Q_val[:, upper]))),
            "lstm": float(np.mean(np.abs(d.y_val - lstm_val) <= z * np.sqrt(lstm_var_val))),
        }
    meta["val_native_coverage_windows"] = val_coverage

    np.savez_compressed(OUT / f"{fd}_seed{seed}.npz", **out)
    meta["seconds"] = time.time() - start_time
    (OUT / f"{fd}_seed{seed}.json").write_text(json.dumps(meta, indent=1, default=float))
    print(
        f"[{fd} s{seed}] done {meta['seconds']:.0f}s val_rmse={meta['val_rmse']} "
        f"lstm_ep={lstm_info['epochs']}",
        flush=True,
    )


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]))
