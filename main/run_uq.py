"""Additional analysis: epistemic uncertainty and locally adaptive conformal.

For one (subset, seed), with the main study's splits:
  * deep ensemble of 5 beta-NLL LSTMs (member 0 = the main-study LSTM);
  * MC dropout (T = 50) on the main-study LSTM;
  * CQR on the gradient-boosting native quantiles;
  * normalised conformal (|y - mu| / sigma) for the single LSTM, the ensemble and MC dropout;
  * standard split conformal for the ensemble and MC-dropout means.
Saves results/raw_uq/{FD}_seed{s}.npz and .json. No metric is computed here.

Usage: python run_uq.py FD001 0
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy.stats import norm

import run_main as RM
from run_main import LEVELS, SCALE

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import conformal as C  # noqa: E402

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results" / "raw_uq"
M_ENS, T_MC = 5, 50


def cq(scores, w, L):
    """Engine-weighted conformal quantile of arbitrary non-conformity scores (same correction as the main study)."""
    return C.conformal_quantile(scores, w, L)


@torch.no_grad()
def predict_mc(m, X, T, seed, bs=4096):
    """MC dropout: dropout layers in train mode, everything else as in eval. Returns (T, n) means and variances."""
    torch.manual_seed(seed)
    m.eval()
    m.lstm.train()  # nn.LSTM applies its inter-layer dropout only in training mode
    mus, vs = [], []
    for _ in range(T):
        a, b = [], []
        for i in range(0, len(X), bs):
            mu, lv = m(torch.from_numpy(X[i : i + bs]))
            a.append(mu.numpy() * SCALE)
            b.append(lv.exp().numpy() * SCALE**2)
        mus.append(np.concatenate(a))
        vs.append(np.concatenate(b))
    m.eval()
    return np.stack(mus), np.stack(vs)


def mixture(mus, vs):
    mu = mus.mean(0)
    alea, epi = vs.mean(0), mus.var(0)
    return mu, alea, epi


def main(fd, seed):
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    saved = dict(np.load(ROOT / "results" / "raw" / f"{fd}_seed{seed}.npz"))
    d = RM.prepare_data(fd, seed)
    X_fit, y_fit, X_val, y_val = d.X_fit, d.y_fit, d.X_val, d.y_val
    X_cal, y_cal, X_test, y_test = d.X_cal, d.y_cal, d.X_test, d.y_test
    F_fit, F_val, F_cal, F_test = d.F_fit, d.F_val, d.F_cal, d.F_test
    test_engines = d.test_engines
    w = C.unit_weights(d.engine_of_cal_window)  # each calibration engine has total weight 1
    out = {"y": y_test, "unit": test_engines}
    meta = {"subset": fd, "seed": seed, "M": M_ENS, "T": T_MC}

    # ---------------- gradient boosting: CQR on the native quantiles
    gbm_point, gbm_quantiles, _ = RM.fit_gbm(F_fit, y_fit, F_val, y_val, seed)
    check = {"gbm": float(np.max(np.abs(gbm_point.predict(F_test) - saved["gbm_point"])))}
    Qc, _ = RM.predict_quantiles(gbm_quantiles, F_cal)
    Qt, _ = RM.predict_quantiles(gbm_quantiles, F_test)
    for L in LEVELS:
        jl, jh = RM.quantile_columns(L)
        E = np.maximum(Qc[:, jl] - y_cal, y_cal - Qc[:, jh])
        q = cq(E, w, L)
        out[f"gbm_adapt_lo_{L}"], out[f"gbm_adapt_hi_{L}"] = Qt[:, jl] - q, Qt[:, jh] + q
        out[f"gbm_adapt_q_{L}"] = np.array(q)

    # ---------------- LSTM ensemble (member 0 = main-study network)
    members = []
    for k in range(M_ENS):
        net, info = RM.train_lstm(X_fit, y_fit, X_val, y_val, seed=1000 + seed + 100 * k)
        members.append(net)
        meta[f"member{k}_epochs"] = info["epochs"]
    mu0 = RM.predict_lstm(members[0], X_test)[0]
    check["lstm"] = float(np.max(np.abs(mu0 - saved["lstm_point"])))
    meta["reproduction_max_abs_diff"] = check
    if max(check.values()) > 1e-3:
        raise RuntimeError(f"re-fit does not reproduce the main study: {check}")

    def preds(X):
        P = [RM.predict_lstm(n, X) for n in members]
        return np.stack([p[0] for p in P]), np.stack([p[1] for p in P])

    ens_c, ens_t = mixture(*preds(X_cal)), mixture(*preds(X_test))
    mc_c = mixture(*predict_mc(members[0], X_cal, T_MC, seed=7000 + seed))
    mc_t = mixture(*predict_mc(members[0], X_test, T_MC, seed=8000 + seed))
    single_c, single_t = RM.predict_lstm(members[0], X_cal), RM.predict_lstm(members[0], X_test)
    single_c = (single_c[0], single_c[1], np.zeros_like(single_c[1]))
    single_t = (single_t[0], single_t[1], np.zeros_like(single_t[1]))

    for name, (mc_, ac, ec), (mt, at, et) in (
        ("ens", ens_c, ens_t),
        ("mcd", mc_c, mc_t),
        ("lstm", single_c, single_t),
    ):
        sc, st = np.sqrt(ac + ec), np.sqrt(at + et)
        if name != "lstm":
            out[f"{name}_point"] = mt
            out[f"{name}_alea_var"], out[f"{name}_epi_var"] = at, et
            out[f"{name}_cal_point"] = mc_
        for L in LEVELS:
            z = norm.ppf(0.5 + L / 2)
            if name != "lstm":
                out[f"{name}_native_lo_{L}"], out[f"{name}_native_hi_{L}"] = (
                    mt - z * st,
                    mt + z * st,
                )
                out[f"{name}_cq_{L}"] = np.array(cq(np.abs(y_cal - mc_), w, L))
            qn = cq(np.abs(y_cal - mc_) / sc, w, L)
            out[f"{name}_adapt_lo_{L}"], out[f"{name}_adapt_hi_{L}"] = mt - qn * st, mt + qn * st
            out[f"{name}_adapt_q_{L}"] = np.array(qn)
        meta[f"{name}_test_mean_sd"] = float(np.mean(st))
        meta[f"{name}_test_epistemic_share"] = float(np.mean(et / (at + et)))

    np.savez_compressed(OUT / f"{fd}_seed{seed}.npz", **out)
    meta["seconds"] = time.time() - t0
    (OUT / f"{fd}_seed{seed}.json").write_text(json.dumps(meta, indent=1, default=float))
    print(
        f"[{fd} s{seed}] uq done {meta['seconds']:.0f}s repro={check} "
        f"epi_share ens={meta['ens_test_epistemic_share']:.3f} mcd={meta['mcd_test_epistemic_share']:.3f}",
        flush=True,
    )


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]))
