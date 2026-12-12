"""Evaluation of the quantile sensitivity check (run_quantile_check.py).

Compares the native gradient-boosting intervals with a fixed 500 iterations
(main analysis) and with the number of iterations chosen on the validation
engines. Writes results/tables/quantile_check.csv and
results/tables/quantile_check_paired.csv.

Usage: python analyze_quantile_check.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from inference import diff_ci, load_arrays, value_ci

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from evaluation import (  # noqa: E402
    HIGH,
    LEVELS,
    SUBSETS,
    band_mask,
    clip_to_range,
    interval_score,
)

ROOT = Path(__file__).resolve().parent
RAW_CHECK = ROOT / "results" / "raw_quantile_check"
TAB = ROOT / "results" / "tables"
TUNED = "gbm_tuned"


def load_all(fd):
    """Arrays of the main analysis plus the tuned quantile intervals.
    Adds keys (model, 'cov' | 'w' | 'is', 'native', level) and the point errors
    of the tuned variant (same point model as 'gbm')."""
    A, y = load_arrays(fd)
    main_files = sorted((ROOT / "results" / "raw").glob(f"{fd}_seed*.npz"))
    check_files = sorted(RAW_CHECK.glob(f"{fd}_seed*.npz"))
    assert [f.name for f in main_files] == [f.name for f in check_files], "runs missing"
    extra, iterations, crossing = {}, [], []
    for f_main, f_check in zip(main_files, check_files):
        run, check = dict(np.load(f_main)), dict(np.load(f_check))
        assert np.array_equal(run["unit"], check["unit"]) and np.array_equal(check["y"], y)
        meta = json.loads(f_check.with_suffix(".json").read_text())
        iterations += [v["iterations"] for v in meta["quantile_models"].values()]
        crossing.append(meta["crossing_rate_test"])
        for level in LEVELS:
            for model, source in (("gbm", run), (TUNED, check)):
                lo = clip_to_range(source[f"{model}_native_lo_{level}"])
                hi = clip_to_range(source[f"{model}_native_hi_{level}"])
                if model == TUNED:
                    extra.setdefault((model, "cov", "native", level), []).append(
                        ((y >= lo) & (y <= hi)).astype(float)
                    )
                    extra.setdefault((model, "w", "native", level), []).append(hi - lo)
                extra.setdefault((model, "is", "native", level), []).append(
                    interval_score(lo, hi, y, 1 - level)
                )
    A.update({k: np.stack(v) for k, v in extra.items()})
    for kind in ("abs", "sq", "abs_raw"):  # the point model is the same
        A[(TUNED, kind)] = A[("gbm", kind)]
    return A, y, iterations, crossing


def main():
    rows, paired = [], []
    for fd in SUBSETS:
        A, y, iterations, crossing = load_all(fd)
        n_seeds, n_engines = A[("gbm", "abs")].shape
        near_failure = band_mask(y, 0, 40)
        for model in ("gbm", TUNED):
            ce, ce_lo, ce_hi = value_ci(A, n_seeds, n_engines, model, "CE", "native")
            row = {
                "subset": fd,
                "quantile_models": "500 iterations" if model == "gbm" else "tuned on validation",
                "CE": ce,
                "CE_lo95": ce_lo,
                "CE_hi95": ce_hi,
                "width_90": float(A[(model, "w", "native", 0.9)].mean()),
                "interval_score_90": float(A[(model, "is", "native", 0.9)].mean()),
                "coverage_90_near_failure": float(
                    A[(model, "cov", "native", 0.9)][:, near_failure].mean()
                ),
            }
            for level in LEVELS:
                row[f"coverage_{int(level * 100)}"] = float(
                    A[(model, "cov", "native", level)].mean()
                )
            if model == TUNED:
                row["iterations_median"] = float(np.median(iterations))
                row["iterations_min"] = int(np.min(iterations))
                row["iterations_max"] = int(np.max(iterations))
                row["crossing_rate_test"] = float(np.mean(crossing))
            rows.append(row)
        # paired differences with engine bootstrap, as in inference.py
        comparisons = [(TUNED, "gbm"), (TUNED, "ridge"), (TUNED, "lstm")]
        for a, b in comparisons:
            diff, lo, hi = diff_ci(A, n_seeds, n_engines, a, b, "CE", "native")
            paired.append(
                {"subset": fd, "A": a, "B": b, "metric": "CE", "level": np.nan}
                | {"diff": diff, "lo95": lo, "hi95": hi}
            )
        for level in HIGH:
            diff, lo, hi = diff_ci(A, n_seeds, n_engines, TUNED, "gbm", "PICP", "native", level)
            paired.append(
                {"subset": fd, "A": TUNED, "B": "gbm", "metric": "PICP", "level": level}
                | {"diff": diff, "lo95": lo, "hi95": hi}
            )
        diff, lo, hi = diff_ci(
            A, n_seeds, n_engines, TUNED, "gbm", "PICP", "native", 0.9, mask=near_failure
        )
        paired.append(
            {"subset": fd, "A": TUNED, "B": "gbm", "metric": "PICP near failure", "level": 0.9}
            | {"diff": diff, "lo95": lo, "hi95": hi}
        )
    table, paired = pd.DataFrame(rows), pd.DataFrame(paired)
    table.to_csv(TAB / "quantile_check.csv", index=False)
    paired.to_csv(TAB / "quantile_check_paired.csv", index=False)
    pd.set_option("display.width", 220)
    print(table.round(3).to_string(index=False))
    print(paired.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
