# Accurate but Overconfident?

**Point accuracy and interval calibration of remaining-useful-life (RUL) models on NASA C-MAPSS**

---

## Research question

**Do RUL models with lower point-prediction error also give better prediction intervals?**

The question is studied in two settings:

1. **Native intervals:** the uncertainty each model produces by itself.
2. **Conformal intervals:** all models wrapped in one shared split-conformal method, calibrated on held-out engines.

## Main results

Seed-averaged over five runs; 95% engine-bootstrap intervals are in `main/results/tables/`.

| Model | RMSE FD001 | RMSE FD004 | 90% coverage, native (FD001 / FD004) | 90% coverage, conformal (FD001 / FD004) | 90% conformal width FD004 (cycles) |
|---|---|---|---|---|---|
| Ridge regression | 14.82 | 18.91 | 0.93 / 0.91 | 0.95 / 0.92 | 54.0 |
| Gradient boosting | **12.63** | **15.02** | **0.85 / 0.83** | 0.94 / 0.92 | **45.4** |
| LSTM (β-NLL) | 16.40 | 16.12 | 0.83 / 0.89 | 0.91 / 0.93 | 48.4 |

- **Native intervals:** the most accurate model (gradient boosting) is the worst calibrated, and it misses one-sidedly: it overestimates remaining life near failure.
- **After split conformal:** all models are close to nominal coverage, and on FD004 interval width follows accuracy for every model pair.
- **Life stage:** constant-width conformal intervals over-cover near failure and under-cover in mid-life.

![Accuracy vs calibration error](main/results/figures/fig3_accuracy_vs_calibration.png)

## Method in brief

| | |
|---|---|
| **Data** | NASA C-MAPSS FD001 (1 operating condition, 1 fault mode) and FD004 (6 conditions, 2 fault modes); 14 sensors, 30-cycle windows, RUL capped at 125 |
| **Splits** | By engine: fitting / validation / 30% calibration / official test set; 5 seeds |
| **Models** | Ridge (Gaussian interval, constant width), LightGBM point model with quantile models (12 levels), 2-layer LSTM with mean and variance heads (β-NLL) |
| **Intervals** | Native, and engine-weighted split conformal with finite-sample correction |
| **Metrics** | PICP, MPIW, interval score, calibration error over 6 levels; RMSE, MAE |
| **Statistics** | Paired engine bootstrap (2,000 resamples) over test engines |

## Repository structure

```
main/                     Experiments and analysis
  run_main.py             Trains the three models for one subset and seed
  analyze_main.py         Metrics, tables and figures
  inference.py            Hypothesis tests (paired engine bootstrap)
  extra_checks.py         Supporting analyses
  run_recal.py, analyze_recal.py   Additional analysis: isotonic recalibration, variance scaling
  run_uq.py, analyze_uq.py         Additional analysis: deep ensemble, MC dropout, CQR, normalised conformal
  run_quantile_check.py, analyze_quantile_check.py   Sensitivity check: quantile models with the number of iterations chosen on validation engines
  results/tables/         All result tables (CSV)
  results/figures/        All figures (PNG, PDF)
  results/tables_lgbm_quantiles/   Results with the first (LightGBM) quantile models, for comparison
src/                      Shared modules: data loading and windows, features, conformal methods, evaluation helpers; test_sanity.py
RUL_colab.ipynb    Runs the whole study in Google Colab
SHA256SUMS.txt            Checksums of the C-MAPSS files used
```

## Reproduce

Requirements: Python 3.12 or newer (results were produced with 3.13), CPU only. Install with `pip install -r requirements.txt`.

1. Download the C-MAPSS text files from the NASA Prognostics Data Repository and put them in `data_raw/`. Check them against `SHA256SUMS.txt`.
2. Run the main study (about 10 minutes on 2 CPU cores):
   ```bash
   cd main
   for fd in FD001 FD004; do for s in 0 1 2 3 4; do python run_main.py $fd $s; done; done
   python analyze_main.py
   python inference.py
   python extra_checks.py
   ```
3. Optional, additional analyses:
   ```bash
   for fd in FD001 FD004; do for s in 0 1 2 3 4; do python run_recal.py $fd $s; python run_uq.py $fd $s; done; done
   python analyze_recal.py
   python analyze_uq.py
   for fd in FD001 FD004; do for s in 0 1 2 3 4; do python run_quantile_check.py $fd $s; done; done
   python analyze_quantile_check.py
   ```

A Colab notebook that runs everything in one go: `RUL_colab.ipynb` (open it in Google Colab).

Re-runs with other library versions can differ in the third decimal place; the conclusions do not change.

## Notes

- Test engines are never used for training, for choosing settings or for calibration.
- The native quantile models use scikit-learn's histogram gradient boosting, because the LightGBM 0.75-quantile model was degenerate (it predicted a constant 125). Results with the LightGBM quantile models are kept in `main/results/tables_lgbm_quantiles/` and lead to the same conclusion.
- The native quantile models are trained for a fixed 500 iterations. When the number of iterations is instead chosen on the validation engines (`run_quantile_check.py`), the calibration error of the native gradient-boosting intervals falls from 0.119 to 0.088 (FD001) and from 0.067 to 0.054 (FD004). The intervals still under-cover at 80% and 90% and gradient boosting remains the least calibrated model, but on FD001 its difference in calibration error to Ridge and to the LSTM is then no longer statistically resolved (`main/results/tables/quantile_check*.csv`).

## Data

NASA C-MAPSS turbofan degradation data (Saxena et al., 2008). The data are not included in this repository.
