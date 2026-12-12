"""Supporting descriptive checks. Writes results/tables/extra_*.csv.

  * point error and native 90% width by band of true RUL;
  * coverage of the conformal half-width on the calibration engines;
  * settings selected in each run;
  * paired differences in native 90% coverage within each band.

Usage: python extra_checks.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import run_main as RM
from inference import diff_ci, load_arrays

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import conformal as C  # noqa: E402
from evaluation import (  # noqa: E402
    BANDS,
    LEVELS,
    MODELS,
    SUBSETS,
    band_mask,
    clip_to_range,
    interval_bounds,
)

RESULTS = Path(__file__).resolve().parent / "results"
TAB = RESULTS / "tables"


def per_run_tables():
    """Band table, calibration-coverage table and settings table, one row per run."""
    band_rows, cal_rows, setting_rows = [], [], []
    for fd in SUBSETS:
        for f in sorted((RESULTS / "raw").glob(f"{fd}_seed*.npz")):
            seed = int(f.stem.split("seed")[1])
            run = dict(np.load(f))
            y = run["y"]
            meta = json.loads(f.with_suffix(".json").read_text())
            setting_rows.append(
                {
                    "subset": fd,
                    "seed": seed,
                    "ridge_alpha": meta["ridge"]["alpha"],
                    "ridge_sigma": meta["ridge"]["sigma"],
                    "gbm_point_trees": meta["gbm"]["trees_point"],
                    "lstm_epochs": meta["lstm"]["epochs"],
                    "ridge_frac_pred_above_125": float(np.mean(run["ridge_point"] > 125)),
                }
            )
            for model in MODELS:
                point = clip_to_range(run[f"{model}_point"])
                lo, hi = interval_bounds(run, model, "native", 0.9)
                width = clip_to_range(hi) - clip_to_range(lo)
                for low, high in BANDS:
                    in_band = band_mask(y, low, high)
                    band_rows.append(
                        {
                            "subset": fd,
                            "seed": seed,
                            "model": model,
                            "band": f"{low}-{high}",
                            "MAE": float(np.mean(np.abs(point - y)[in_band])),
                            "native_width_90": float(width[in_band].mean()),
                        }
                    )
            # coverage of the conformal half-width on the calibration engines themselves
            data = RM.prepare_data(fd, seed)
            weights = C.unit_weights(data.engine_of_cal_window)
            weights = weights / weights.sum()
            for model in MODELS:
                point_cal = run[f"{model}_cal_point"]
                assert len(point_cal) == len(data.y_cal)
                for level in LEVELS:
                    half_width = float(run[f"{model}_cq_{level}"])
                    covered = np.abs(data.y_cal - point_cal) <= half_width
                    cal_rows.append(
                        {
                            "subset": fd,
                            "seed": seed,
                            "model": model,
                            "level": level,
                            "cal_engine_weighted_coverage": float(weights @ covered),
                            "target": min(1.0, level * (1 + 1 / len(data.cal_engines))),
                        }
                    )
    return pd.DataFrame(band_rows), pd.DataFrame(cal_rows), pd.DataFrame(setting_rows)


def native_band_differences():
    """Paired differences in native 90% coverage between models, within each band."""
    rows = []
    for fd in SUBSETS:
        A, y = load_arrays(fd)
        n_seeds, n_engines = A[("ridge", "abs")].shape
        for low, high in BANDS:
            in_band = band_mask(y, low, high)
            for a, b in (("gbm", "ridge"), ("gbm", "lstm"), ("lstm", "ridge")):
                diff, lo95, hi95 = diff_ci(
                    A, n_seeds, n_engines, a, b, "PICP", "native", 0.90, mask=in_band
                )
                rows.append(
                    {
                        "subset": fd,
                        "band": f"{low}-{high}",
                        "A": a,
                        "B": b,
                        "diff": diff,
                        "lo95": lo95,
                        "hi95": hi95,
                    }
                )
    return pd.DataFrame(rows)


def main():
    bands, cal, settings = per_run_tables()
    by_band = (
        bands.groupby(["subset", "model", "band"])[["MAE", "native_width_90"]].mean().reset_index()
    )
    by_band.to_csv(TAB / "extra_by_band.csv", index=False)
    cal_coverage = (
        cal.groupby(["subset", "model", "level"])[["cal_engine_weighted_coverage", "target"]]
        .mean()
        .reset_index()
    )
    cal_coverage.to_csv(TAB / "extra_calibration_engine_coverage.csv", index=False)
    settings.to_csv(TAB / "extra_hyperparameters.csv", index=False)
    paired = native_band_differences()
    paired.to_csv(TAB / "extra_native_band_paired.csv", index=False)

    pd.set_option("display.width", 200)
    print(by_band.round(2).to_string(index=False))
    print(cal_coverage[cal_coverage.level.isin([0.8, 0.9, 0.95])].round(3).to_string(index=False))
    print(settings.round(2).to_string(index=False))
    print(paired.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
