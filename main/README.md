# Experiments and analysis (C-MAPSS FD001, FD004)

Order of work:
1. `run_main.py <FD001|FD004> <seed>` for seeds 0-4 -> `results/raw/`
2. `analyze_main.py` -> metrics tables and figures in `results/tables/`, `results/figures/`
3. `inference.py` -> hypothesis tests with bootstrap intervals (`hypotheses_primary.csv`, `hypotheses_two_level.csv`); `extra_checks.py` -> supporting analyses (`extra_*.csv`)
4. Additional analysis, recalibration: `run_recal.py <FD001|FD004> <seed>` for seeds 0-4 -> `results/raw_recal/`; then `analyze_recal.py` -> `recal_*.csv` and `fig5_recalibration`
5. Additional analysis, epistemic uncertainty and adaptive conformal: `run_uq.py <FD001|FD004> <seed>` for seeds 0-4 -> `results/raw_uq/` (about 30 min on 2 cores); then `analyze_uq.py` -> `uq_*.csv` and `fig6_uq`
6. Sensitivity check, quantile models tuned on validation engines: `run_quantile_check.py <FD001|FD004> <seed>` for seeds 0-4 -> `results/raw_quantile_check/`; then `analyze_quantile_check.py` -> `quantile_check.csv`, `quantile_check_paired.csv`
7. Results with the first (LightGBM) quantile models are kept for comparison in `results/raw_lgbm_quantiles/` and `results/tables_lgbm_quantiles/`.

Requires the C-MAPSS text files in `../data_raw/` (see `../SHA256SUMS.txt`) and the shared modules in `../src/`.
