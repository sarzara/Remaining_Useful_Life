"""Sanity tests for the data pipeline and the conformal quantile.

Run from the src folder:  python test_sanity.py
(needs the C-MAPSS files in data_raw/)
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

import conformal as C
from data import load, windows, regime_stats, normalise, RAW, WINDOW, RUL_CAP
from models import handcrafted

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "main"))


def test_data_integrity():
    """Training engines run to failure; the last test window has the official RUL."""
    for fd in ("FD001", "FD004"):
        train = load(fd, "train")
        assert (train.groupby("unit")["rul"].min() == 0).all()
        assert train["rul_capped"].max() == RUL_CAP

        test = load(fd, "test")
        X = normalise(test, regime_stats(train))
        Xw, y_capped, y_raw, units = windows(test, X, last_only=True)
        assert len(Xw) == test.unit.nunique() and Xw.shape[1] == WINDOW
        official = pd.read_csv(RAW / f"RUL_{fd}.txt", header=None)[0].values
        assert np.allclose(y_raw, official), fd


def test_split_has_no_overlap():
    """No engine is used in more than one role, and the sizes are as reported."""
    from run_main import split_engines

    for n_engines, expected in ((100, (60, 10, 30)), (249, (148, 26, 75))):
        fit, val, cal = split_engines(np.arange(1, n_engines + 1), seed=0)
        assert (len(fit), len(val), len(cal)) == expected
        assert len(set(fit) | set(val) | set(cal)) == n_engines


def test_conformal_quantile_by_hand():
    """Ten engines with one window each and scores 1..10. At level 0.8 the
    corrected rank is ceil(0.8 * 11) = 9, so the quantile is 9."""
    scores = np.arange(1.0, 11.0)
    weights = C.unit_weights(np.arange(10))
    assert C.conformal_quantile(scores, weights, 0.8) == 9.0


def test_too_few_engines_gives_infinite_interval():
    """A 95% interval needs at least 19 calibration engines."""
    rng = np.random.default_rng(1)
    for n_engines, finite in ((18, False), (19, True)):
        units = np.repeat(np.arange(n_engines), 10)
        q = C.conformal_quantile(np.abs(rng.normal(size=len(units))), C.unit_weights(units), 0.95)
        assert np.isfinite(q) == finite


def test_engine_weighting():
    """An engine with many windows must not count more than one with few."""
    units = np.array([0] * 98 + [1, 2])  # engine 0 has 98 windows
    scores = np.array([0.0] * 98 + [5.0, 7.0])
    weights = C.unit_weights(units)
    assert np.isclose(weights[units == 0].sum(), 1.0)
    # by windows, 98% of the scores are 0; by engines only one third is
    assert C.conformal_quantile(scores, weights, 0.5) == 5.0


def test_coverage_on_simulated_engines():
    """Split conformal covers about 90% of new engines when engines are exchangeable."""
    rng = np.random.default_rng(0)
    covered = []
    for _ in range(300):
        engine_effect = rng.normal(size=31)  # 30 calibration engines + 1 test engine
        cal_units = np.repeat(np.arange(30), 20)
        cal_scores = np.abs(engine_effect[cal_units] + rng.normal(size=len(cal_units)))
        q = C.conformal_quantile(cal_scores, C.unit_weights(cal_units), 0.90)
        test_score = abs(engine_effect[30] + rng.normal())
        covered.append(test_score <= q)
    assert 0.86 <= np.mean(covered) <= 0.97, np.mean(covered)
    return float(np.mean(covered))


def test_window_features():
    """A sensor that rises by 2 per cycle has slope 2; there are 4 features per sensor."""
    t = np.arange(WINDOW, dtype=np.float32)
    window = np.stack([2 * t, np.ones(WINDOW, dtype=np.float32)], axis=1)[None]  # (1, 30, 2)
    F = handcrafted(window)
    assert F.shape == (1, 8)
    last, mean, std, slope = F[0, 0:2], F[0, 2:4], F[0, 4:6], F[0, 6:8]
    assert np.allclose(last, [58.0, 1.0]) and np.allclose(mean, [29.0, 1.0])
    assert np.allclose(slope, [2.0, 0.0], atol=1e-4)
    assert np.isclose(std[1], 0.0)  # a constant sensor has no spread


def test_interval_score():
    """Width only when the truth is inside; width plus 2/alpha times the miss otherwise."""
    from analyze_main import interval_score

    assert interval_score(40.0, 80.0, 60.0, 0.1) == 40.0
    assert np.isclose(interval_score(40.0, 80.0, 35.0, 0.1), 40.0 + 20 * 5)


if __name__ == "__main__":
    test_data_integrity()
    test_split_has_no_overlap()
    test_conformal_quantile_by_hand()
    test_too_few_engines_gives_infinite_interval()
    test_engine_weighting()
    print("simulated coverage at nominal 0.90:", test_coverage_on_simulated_engines())
    test_window_features()
    test_interval_score()
    print("ALL SANITY TESTS PASSED")
