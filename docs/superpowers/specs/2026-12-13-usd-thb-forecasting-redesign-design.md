# USD/THB Forecasting Redesign Specification

**Date:** 2026-12-13
**Status:** Draft for review
**Author:** Chetsada Phummee (redesigned collaboratively)

## 1. Problem Statement & Goals

The existing repository contains two standalone notebooks (`USD_THB_Univariate.ipynb` and `USD_THB_Multivariate.ipynb`) with duplicated helper code and several methodological weaknesses:

1. **Artificially short dataset:** `USD_THB_Univariate.ipynb` embeds 3,688 trading days (`2012-01-03` to `2026-09-30`), yet slices away 2012–2023 to match the 689-row `2024-01-02` to `2026-09-30` multivariate snapshot.
2. **Weak evaluation design:** Only 103 validation observations and 85 test observations (and the test window was revised after inspecting earlier 2026 outputs, breaking holdout integrity). Models are refitted daily on a single seed (`SEED=42`) and compared only on 1-step-ahead level RMSE without statistical significance tests or multi-horizon evaluation.
3. **Target/feature mismatch:** `XGBoost` predicts raw FX levels directly from raw lags (causing severe level-extrapolation error: Test RMSE `0.148997` univariate vs Random Walk `0.125773`).
4. **Unverified macro alignment & duplication:** Macro series lack explicit publication-lag rules, and ~18KB of training/evaluation code is duplicated across two notebooks with no automated tests or saved result artifacts.

### Redesign Goals

- Unlock the full 2012–2026 historical timeline for evaluation across multiple volatility regimes while bounding each rolling training window (~3–4 years) to avoid stale-regime dilution.
- Replace the ad-hoc 103/85 split with a **multi-fold regime Walk-Forward CV (`F1–F3`)** plus an **untouched final holdout (`H1`)** opened only once.
- Add **multi-horizon evaluation (`h = 1, 5, 20` business days)**, **periodic refits**, **multi-seed stability** for neural models, and formal statistical tests (**Diebold-Mariano with Newey-West HAC**, **block-bootstrap 95% CIs**, and **directional accuracy tests**).
- Fix target/feature design by forecasting **log returns** with stationary features and strict per-window scaling.
- Consolidate duplicated notebook code into a tested Python package (`src/usd_thb_forecasting/`), a CLI runner saving reproducible artifacts to `results/`, an `EXPERIMENT_LOG.md`, and **one unified narrative notebook** (`USD_THB_Forecasting.ipynb`).

---

## 2. Repository & Package Architecture

```text
usd-thb-forecasting/
├── pyproject.toml
├── README.md
├── EXPERIMENT_LOG.md
├── USD_THB_Forecasting.ipynb          # Single unified narrative notebook
├── legacy/                            # Preserved original notebooks for reference
│   ├── USD_THB_Univariate.ipynb
│   └── USD_THB_Multivariate.ipynb
├── data/
│   ├── usd_thb_univariate.csv         # 3,688 rows (2012-01-03 .. 2026-09-30)
│   ├── usd_thb_multivariate.csv       # Extended aligned macro + FX dataset
│   └── manifest.json                  # Source metadata, retrieval date, lag rules, SHA-256
├── scripts/
│   └── build_datasets.py              # Reproducible extraction & macro fetch/alignment
├── src/
│   └── usd_thb_forecasting/
│       ├── __init__.py
│       ├── config.py                  # ExperimentConfig, FoldSpec, RunMode
│       ├── data.py                    # Loaders, schema checks, publication-lag alignment
│       ├── features.py                # Stationary target/feature builders & window scalers
│       ├── models/
│       │   ├── __init__.py
│       │   ├── base.py                # Uniform BaseForecaster protocol
│       │   ├── baselines.py           # RandomWalk, HistoricalDrift, Ridge, ARIMA/ARIMAX
│       │   ├── trees.py               # XGBoost direct multi-horizon return forecaster
│       │   ├── neural.py              # RNN, LSTM, Transformer (multi-seed, early stop)
│       │   └── foundation.py          # Optional Chronos / TimesFM wrappers
│       ├── evaluation.py              # Walk-forward schedule, periodic refit, metrics
│       ├── stats_tests.py             # Diebold-Mariano (HAC + HLN), block bootstrap, PT/binom
│       ├── reporting.py               # Tables, artifact serialization, diagnostic plots
│       └── cli.py                     # CLI entrypoint (`python -m usd_thb_forecasting.cli`)
├── tests/
│   ├── test_data_alignment.py         # Schema, past-only ffill, publication-lag & no-lookahead
│   ├── test_features_and_splits.py    # Rolling boundaries, scaler isolation, perturbation test
│   ├── test_stats_tests.py            # DM HAC, HLN correction, block bootstrap, DA tests
│   └── test_pipeline_smoke.py         # End-to-end smoke run across horizons & models
└── results/                           # Generated experiment outputs (gitignored or selective)
```

---

## 3. Data Pipeline & No-Lookahead Guarantees

### 3.1 Univariate Dataset (`data/usd_thb_univariate.csv`)

- Extracted directly from the original `USD_THB_Univariate.ipynb` `SNAPSHOT_RECORDS`: **3,688 observations** (`2012-01-03` through `2026-09-30`).
- Columns: `date`, `usd_thb`.
- Validation rules: strictly increasing unique dates, finite positive `usd_thb`, no NaNs.

### 3.2 Multivariate Dataset (`data/usd_thb_multivariate.csv`)

- Target channels matching the original study:
  1. `usd_thb` (THB per USD)
  2. `rate_diff` (Interest rate differential)
  3. `inflation_diff` (Inflation differential, TH − US, pp)
  4. `brent_close` (Brent oil close)
  5. `vix_close` (VIX close)
- `scripts/build_datasets.py` retrieves public historical series as far back as all channels are cleanly available (targeting `2012-01-03` .. `2026-09-30`, or earliest clean common start date) and reconciles/records provenance in `data/manifest.json`.
- **Strict Past-Only Alignment & Publication Lag Rules:**
  - **Daily market series (`brent_close`, `vix_close`):** Aligned by trading date `<= t`, using past-only `ffill` for non-overlapping market holidays (never backward-filled or interpolated from future dates). Missingness/fill events are recorded in an audit log.
  - **Low-frequency macro series (`inflation_diff`, policy/monthly `rate_diff` if monthly):** Shifted forward by an explicit `publication_lag_days` (minimum 31 calendar days / end-of-following-month release convention for monthly CPI) before daily alignment and `ffill`, preventing lookahead bias from unannounced monthly releases.
- **Fair Univariate vs. Multivariate Comparison Rule:** Whenever comparing univariate models against multivariate models in ablation tables, both run on the exact same intersecting date index and identical fold boundaries.

---

## 4. Evaluation Methodology

### 4.1 Multi-Regime Walk-Forward CV + Untouched Holdout

Instead of a single 103-day validation slice and a revised 85-day test slice, evaluation uses rolling estimation windows over multi-year regime folds:

- **Rolling Estimation Window (`W`):** Default `W = 756` trading days (~3 years), preventing stale 2012 low-volatility dynamics from diluting recent regimes while keeping enough samples for variance estimation. Window size (`500` vs `756` vs `1000`) is tested as a controlled ablation on CV.
- **Cross-Validation Folds (for model, feature, and hyperparameter selection):**
  - `F1` (Pre-COVID / Low-Volatility): `2018-01-02` – `2019-12-31`
  - `F2` (COVID Shock & Recovery): `2020-01-02` – `2021-12-31`
  - `F3` (Rate Tightening & High-Volatility): `2022-01-03` – `2024-12-31`
  *(If the multivariate dataset starts later than 2015, available CV folds begin at `earliest_date + W` while preserving the `F2`/`F3` regime boundaries.)*
- **Untouched Final Holdout (`H1`):**
  - `H1`: `2025-01-02` – `2026-09-30` (~438 trading days).
  - Locked behind `unlock_holdout=False` (CLI flag `--unlock-holdout`). `H1` is evaluated **once** after all CV decisions, feature ablations, and hyperparameters are frozen.

### 4.2 Refit Cadence & Multi-Horizon Forecasting

- **Refit cadence:** Models re-estimate every `refit_every = 20` trading days (~monthly) by default (configurable `1, 5, 20`). Between refits, forecasts at origin `t` still consume realized observable history up to `t` with zero target leakage.
- **Horizons:** `horizons = [1, 5, 20]` business days (`~1 day`, `~1 week`, `~1 month`), evaluated primarily via **Direct multi-horizon** models (one specialized forecast head/model per `h`) so multi-step errors do not compound macro assumptions, with optional Recursive comparison on univariate models.

### 4.3 Metrics & Statistical Significance

For each `(fold, model, horizon)`:
- **Point accuracy:** `RMSE`, `MAE`, `MAPE_pct`, `Return_MAE_bps` (basis points on log return).
- **Directional accuracy:** `DA_pct_nonflat` on `sign(P_{t+h} - P_t)` vs realized non-zero moves, paired with an exact binomial / Pesaran-Timmermann directional test.
- **Diebold-Mariano (DM) Test vs. Random Walk:**
  - Loss differential $d_t = L(e_{t,h}^{\text{model}}) - L(e_{t,h}^{\text{RW}})$ for squared error ($L(e) = e^2$) and absolute error ($L(e) = |e|$).
  - Long-run variance estimated via **Newey-West HAC** with Bartlett kernel and truncation lag $q = h - 1$ (handling overlapping multi-step forecast errors), plus **Harvey-Leybourne-Newbold (HLN)** finite-sample adjustment.
- **Block Bootstrap 95% Confidence Intervals:** Stationary / moving block bootstrap (`B = 1000`, block length $\max(5, h)$) on paired loss series to report 95% CIs for $\Delta\text{RMSE}$ vs Random Walk.
- **Multi-Seed Stability:** Neural models train across `seeds = [42, 43, 44, 45, 46]`, reporting mean ± std of metrics across seeds as well as the seed-ensemble prediction.

---

## 5. Target Transformation, Features & Models

### 5.1 Stationary Target & Feature Engineering

- **Forecast Target:** $h$-step log return $r_{t,h} = \ln(P_{t+h} / P_t)$, inverted back to price level via $\hat{P}_{t+h} = P_t \exp(\hat{r}_{t,h})$. Predicting returns removes non-stationary level drift and eliminates tree-model extrapolation failure.
- **Univariate Features (computed strictly using data $\le t$):**
  - Lagged log returns ($1, 2, 3, 5, 10, 20$ days) and multi-window momentum ($5, 20, 60$ days).
  - Rolling realized return volatility ($5, 20, 60$ days).
  - Price mean-reversion z-scores relative to $20$-day and $60$-day rolling mean/std.
  - Calendar day-of-week cyclical encodings (`sin`/`cos`).
- **Multivariate Features (added in controlled ablations):**
  - Lagged stationary macro levels (`rate_diff`, `inflation_diff`, `log(vix_close)`).
  - Macro changes/returns (`Δrate_diff`, `Δinflation_diff`, `log_return(brent_close)`, `Δlog(vix_close)` across 1d/5d/20d) and rolling 20d Brent volatility.
- **Scaling:** `StandardScaler` is instantiated and fit **strictly inside each rolling training window** (`[t - W + 1, t]`), never across folds or future rows.

### 5.2 Model Suite (`BaseForecaster` Interface)

1. **Random Walk (`RandomWalkForecaster`):** $\hat{r}_{t,h} = 0 \implies \hat{P}_{t+h} = P_t$.
2. **Historical Drift (`DriftForecaster`):** Rolling mean $h$-step return inside the estimation window.
3. **Regularized Linear (`RidgeForecaster`):** `RidgeCV` on standardized stationary features.
4. **Classical Time Series (`ArimaForecaster`):** `statsmodels` SARIMAX on 1-step returns (with optional exogenous macro changes for ARIMAX), iterated/direct to horizon $h$.
5. **Gradient Boosting (`XGBoostForecaster`):** Direct per-horizon `XGBRegressor` with L1/L2 regularization (`reg_alpha`, `reg_lambda`), subsampling, and internal chronological early stopping (last 15% of the rolling window).
6. **Neural Sequence Models (`SequenceForecaster`):** `RNN`, `LSTM`, `Transformer` predicting scaled return $\hat{r}_{t,h}$ from lookback sequence `[t - L + 1, ..., t]`, trained with `AdamW`, gradient clipping, and internal chronological early stopping on the trailing 15% of each estimation window.
7. **Optional Foundation Models (`FoundationForecaster`):** Zero-shot `Chronos` and `TimesFM` wrappers (univariate reference) guarded behind optional dependencies so core runs and tests do not require HuggingFace/GPU weights.

### 5.3 Controlled Ablation Discipline

Following the discipline established in `EXPERIMENT_LOG.md`, every modeling/feature change is evaluated against the primary baseline (`RandomWalk` and `Ridge` univariate) on CV (`F1–F3`):
- Adopt complexity (e.g., multivariate macro channels or neural architectures) only if it improves mean CV RMSE across folds and shows consistent DM direction/stability; negative or neutral ablations (e.g., macro features hurting out-of-sample RMSE) are explicitly retained and documented as findings rather than silently dropped.

---

## 6. Single Narrative Notebook, CLI & Error Handling

### 6.1 `USD_THB_Forecasting.ipynb`

Organized into 6 focused sections backed by `src/usd_thb_forecasting/`:
1. **Setup & Data Audit:** Environment check (local & Colab bootstrap), load datasets + `manifest.json`, display cleaning & publication-lag audit.
2. **EDA & Regime Analysis (2012–2026):** Yearly volatility/level regime chart, ADF/KPSS stationarity tests on levels vs returns, ACF/PACF, and rolling correlations with macro predictors.
3. **Walk-Forward Validation & Baselines:** Visualize `W=756` rolling windows over `F1`, `F2`, `F3`, and locked `H1`; benchmark Random Walk, Drift, Ridge, and ARIMA across `h = 1, 5, 20`.
4. **Univariate ML & Neural Comparison:** XGBoost (return target), RNN, LSTM, Transformer (multi-seed), optional Chronos/TimesFM, with DM tests and block-bootstrap CIs.
5. **Multivariate Controlled Ablations & Diagnostics:** Side-by-side Univariate vs `+Macro` ablations on aligned dates, permutation/SHAP-style or coefficient importance, and error breakdown by volatility regime.
6. **Final Untouched Holdout (`H1`):** Guarded by `UNLOCK_HOLDOUT = False`; runs or displays the single locked evaluation on `2025-01-02 .. 2026-09-30`.

### 6.2 CLI & Artifacts

`python -m usd_thb_forecasting.cli` supports:
- `--mode smoke|full`
- `--experiment univariate|multivariate|ablation`
- `--horizons 1 5 20`
- `--refit-every 20`
- `--seeds 42 43 44 45 46`
- `--unlock-holdout` (default false)
- `--include-foundation` (default false)

Outputs are written to `results/<run_name>/` (`config.json`, `fold_metrics.csv`, `dm_tests.csv`, `predictions.csv`, and diagnostic PNGs).

### 6.3 Error Handling & Testing (`pytest`)

- **Fail-fast guards:** Raise explicit `ValueError` on duplicate/non-monotonic dates, non-positive prices, NaN/inf inputs, `refit_every < 1`, invalid horizon/window geometry, or any attempt to evaluate `H1` without explicit unlock.
- **Automated Test Suite (`tests/`):**
  1. `test_data_alignment.py`: Verifies univariate 3,688-row schema, past-only `ffill` (never future interpolation), and monthly publication-lag shifting.
  2. `test_features_and_splits.py`: **Future-perturbation leakage test**—modifies rows `> t` and asserts identical features, scaler parameters, and predictions at origin `t`; checks `F1/F2/F3/H1` non-overlap.
  3. `test_stats_tests.py`: Verifies DM statistic signs, Newey-West HAC positive semi-definiteness for `h > 1`, HLN adjustment, and block-bootstrap CI coverage/bounds.
  4. `test_pipeline_smoke.py`: Runs an end-to-end smoke benchmark (`RandomWalk`, `Ridge`, `XGBoost`, `LSTM`) across `h=[1, 5]` and checks output schema and artifact creation.
