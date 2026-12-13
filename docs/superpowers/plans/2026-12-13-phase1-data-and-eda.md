# Phase 1: Data Pipeline, Package Scaffolding & EDA Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build the `usd_thb_forecasting` Python package scaffold, extract the full 3,688-row univariate dataset (`2012-01-03` .. `2026-09-30`), build a consistent 2012–2026 multivariate dataset with explicit no-lookahead publication lags, and produce reproducible EDA & stationarity diagnostics—stopping before Phase 2 so the user can choose windows, evaluation folds, and features from real data.

**Architecture:** Extract shared validation, loading, publication-lag alignment, and EDA/stationarity diagnostics into `src/usd_thb_forecasting/`, backed by `scripts/build_datasets.py` for generating reproducible CSV snapshots (`data/`) with SHA-256 provenance (`data/manifest.json`), `tests/` for TDD verification, and the opening Sections 1–2 of `USD_THB_Forecasting.ipynb`. Legacy notebooks remain untouched in root during Phase 1 until unified in Phase 2/3.

**Tech Stack:** Python 3.13, `numpy>=2.0`, `pandas>=2.2`, `statsmodels>=0.14`, `scipy>=1.14`, `matplotlib>=3.8`, `requests>=2.31`, `pytest>=8.0`, `nbformat>=5.10`.

**Spec:** [docs/superpowers/specs/2026-12-13-usd-thb-forecasting-redesign-design.md](../specs/2026-12-13-usd-thb-forecasting-redesign-design.md)

## Global Constraints

- Target date span for datasets: `2012-01-03` through `2026-09-30` (matching the 3,688 trading days in `USD_THB_Univariate.ipynb`).
- Strict past-only alignment: daily market series (`brent_close`, `vix_close`) use past-only `ffill`; monthly macro series (`inflation_diff`, or monthly rate series if used) shift forward by explicit publication lag before daily alignment.
- Fail-fast validation: raise `ValueError` on duplicate/non-monotonic dates, missing target values, or non-positive finite prices (`usd_thb`, `brent_close`, `vix_close`).
- User decision gate: do NOT hardcode final modeling windows (`W`), CV fold boundaries (`F1..F3`, `H1`), or engineered model features in Phase 1; expose configurable dataclasses/helpers and stop after EDA to ask the user.

---

### Task 1: Package Scaffolding & Configuration

**Files:**
- Create: `pyproject.toml`
- Create: `src/usd_thb_forecasting/__init__.py`
- Create: `src/usd_thb_forecasting/config.py`
- Test: `tests/test_config.py`

**Interfaces:**
- Consumes: standard library `dataclasses`, `pathlib.Path`
- Produces:
  - `DataPaths(root: Path, univariate_csv: Path, multivariate_csv: Path, manifest_json: Path)`
  - `PublicationLagConfig(cpi_lag_days: int = 45, rate_lag_days: int = 0)`
  - `default_paths(root: Path | None = None) -> DataPaths`

- [ ] **Step 1: Write the failing test**

Create `tests/test_config.py`:

```python
from pathlib import Path
import pytest

from usd_thb_forecasting.config import DataPaths, PublicationLagConfig, default_paths


def test_default_paths_point_to_data_dir(tmp_path: Path) -> None:
    paths = default_paths(tmp_path)
    assert isinstance(paths, DataPaths)
    assert paths.univariate_csv == tmp_path / "data" / "usd_thb_univariate.csv"
    assert paths.multivariate_csv == tmp_path / "data" / "usd_thb_multivariate.csv"
    assert paths.manifest_json == tmp_path / "data" / "manifest.json"


def test_publication_lag_config_rejects_negative_lags() -> None:
    cfg = PublicationLagConfig(cpi_lag_days=45, rate_lag_days=0)
    assert cfg.cpi_lag_days == 45
    with pytest.raises(ValueError, match="non-negative"):
        PublicationLagConfig(cpi_lag_days=-1)
    with pytest.raises(ValueError, match="non-negative"):
        PublicationLagConfig(rate_lag_days=-5)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_config.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'usd_thb_forecasting'`

- [ ] **Step 3: Write `pyproject.toml`, `__init__.py`, and `config.py`**

Create `pyproject.toml`:

```toml
[build-system]
requires = ["setuptools>=68"]
build-backend = "setuptools.build_meta"

[project]
name = "usd-thb-forecasting"
version = "0.2.0"
description = "Walk-forward USD/THB exchange rate forecasting with statistical rigor"
requires-python = ">=3.11"
dependencies = [
    "numpy>=2.0",
    "pandas>=2.2",
    "scipy>=1.14",
    "statsmodels>=0.14",
    "scikit-learn>=1.5",
    "xgboost>=2.0,<4",
    "torch>=2.2",
    "matplotlib>=3.8",
    "requests>=2.31",
    "tqdm>=4.66",
]

[project.optional-dependencies]
dev = ["pytest>=8.0", "nbformat>=5.10", "ipykernel>=6"]
foundation = ["chronos-forecasting>=2.0,<3", "transformers>=4.41,<5", "timesfm[torch]==2.0.2"]

[tool.setuptools.packages.find]
where = ["src"]

[tool.pytest.ini_options]
testpaths = ["tests"]
pythonpath = ["src"]
```

Create `src/usd_thb_forecasting/__init__.py`:

```python
"""USD/THB walk-forward forecasting package."""

from usd_thb_forecasting.config import DataPaths, PublicationLagConfig, default_paths

__all__ = ["DataPaths", "PublicationLagConfig", "default_paths"]
```

Create `src/usd_thb_forecasting/config.py`:

```python
"""Configuration dataclasses and repository path helpers."""

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class DataPaths:
    root: Path
    univariate_csv: Path
    multivariate_csv: Path
    manifest_json: Path


@dataclass(frozen=True)
class PublicationLagConfig:
    cpi_lag_days: int = 45
    rate_lag_days: int = 0

    def __post_init__(self) -> None:
        if self.cpi_lag_days < 0 or self.rate_lag_days < 0:
            raise ValueError("Publication lags must be non-negative calendar days.")


def default_paths(root: Path | None = None) -> DataPaths:
    base = Path.cwd() if root is None else Path(root)
    data_dir = base / "data"
    return DataPaths(
        root=base,
        univariate_csv=data_dir / "usd_thb_univariate.csv",
        multivariate_csv=data_dir / "usd_thb_multivariate.csv",
        manifest_json=data_dir / "manifest.json",
    )
```

- [ ] **Step 4: Install package editable & run tests**

Run: `pip install --no-build-isolation --no-deps -e . && pytest tests/test_config.py -v`
Expected: PASS (2 tests passed)

- [ ] **Step 5: Commit**

```bash
git add pyproject.toml src/usd_thb_forecasting/__init__.py src/usd_thb_forecasting/config.py tests/test_config.py
git commit -m "feat: scaffold usd_thb_forecasting package and config"
```

---

### Task 2: Univariate Extraction, Schema Validation & Past-Only Alignment Core

**Files:**
- Create: `src/usd_thb_forecasting/data.py`
- Create: `scripts/build_datasets.py` (univariate extraction first)
- Test: `tests/test_data_alignment.py`

**Interfaces:**
- Consumes: `PublicationLagConfig` from `usd_thb_forecasting.config`
- Produces:
  - `UNIVARIATE_COLS = ["date", "usd_thb"]`
  - `MULTIVARIATE_COLS = ["date", "usd_thb", "rate_diff", "inflation_diff", "brent_close", "vix_close"]`
  - `validate_fx_frame(frame: pd.DataFrame, required_cols: list[str], positive_cols: tuple[str, ...]) -> pd.DataFrame`
  - `align_series_past_only(target_dates: pd.Series, source_dates: pd.Series, values: pd.Series, lag_days: int = 0) -> tuple[pd.Series, pd.DataFrame]`
  - `load_univariate(csv_path: Path) -> pd.DataFrame`
  - `load_multivariate(csv_path: Path) -> pd.DataFrame`
  - `extract_univariate_snapshot(notebook_path: Path) -> pd.DataFrame`

- [ ] **Step 1: Write failing tests for validation and past-only alignment**

Create `tests/test_data_alignment.py`:

```python
from pathlib import Path
import pandas as pd
import pytest

from usd_thb_forecasting.data import (
    align_series_past_only,
    load_univariate,
    validate_fx_frame,
)


def test_validate_fx_frame_rejects_duplicate_or_non_positive() -> None:
    bad_dup = pd.DataFrame(
        {"date": ["2024-01-02", "2024-01-02"], "usd_thb": [34.1, 34.2]}
    )
    with pytest.raises(ValueError, match="unique"):
        validate_fx_frame(bad_dup, ["date", "usd_thb"], positive_cols=("usd_thb",))

    bad_neg = pd.DataFrame(
        {"date": ["2024-01-02", "2024-01-03"], "usd_thb": [34.1, 0.0]}
    )
    with pytest.raises(ValueError, match="positive"):
        validate_fx_frame(bad_neg, ["date", "usd_thb"], positive_cols=("usd_thb",))


def test_align_series_past_only_respects_publication_lag_and_never_uses_future() -> None:
    target_dates = pd.Series(pd.to_datetime(["2024-02-01", "2024-02-14", "2024-02-15", "2024-02-20"]))
    # January CPI observation stamped 2024-01-01; with 45-day lag it becomes available on 2024-02-15
    source_dates = pd.Series(pd.to_datetime(["2023-12-01", "2024-01-01", "2024-02-01"]))
    values = pd.Series([1.5, 2.0, 9.9])

    aligned, audit = align_series_past_only(target_dates, source_dates, values, lag_days=45)

    assert aligned.iloc[0] == pytest.approx(1.5)  # 2023-12-01 + 45d = 2024-01-15 <= 2024-02-01
    assert aligned.iloc[1] == pytest.approx(1.5)  # 2024-02-14 < 2024-02-15 -> still Dec CPI
    assert aligned.iloc[2] == pytest.approx(2.0)  # 2024-02-15 >= 2024-01-01 + 45d -> Jan CPI
    assert aligned.iloc[3] == pytest.approx(2.0)  # Feb CPI (2024-02-01 + 45d = Mar 17) not leaked
    assert "available_date" in audit.columns


def test_extracted_univariate_csv_has_full_history() -> None:
    csv_path = Path("data/usd_thb_univariate.csv")
    df = load_univariate(csv_path)
    assert len(df) == 3688
    assert df["date"].iloc[0] == pd.Timestamp("2012-01-03")
    assert df["date"].iloc[-1] == pd.Timestamp("2026-09-30")
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_data_alignment.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'usd_thb_forecasting.data'`

- [ ] **Step 3: Implement `src/usd_thb_forecasting/data.py` and univariate extraction in `scripts/build_datasets.py`**

Create `src/usd_thb_forecasting/data.py`:

```python
"""Data loading, schema validation, and leakage-safe time-series alignment."""

from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

UNIVARIATE_COLS = ["date", "usd_thb"]
MULTIVARIATE_COLS = [
    "date",
    "usd_thb",
    "rate_diff",
    "inflation_diff",
    "brent_close",
    "vix_close",
]


def validate_fx_frame(
    frame: pd.DataFrame,
    required_cols: list[str],
    positive_cols: tuple[str, ...] = ("usd_thb",),
) -> pd.DataFrame:
    """Validate chronological dates, finiteness, and positivity."""
    missing = [c for c in required_cols if c not in frame.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    out = frame[required_cols].copy()
    out["date"] = pd.to_datetime(out["date"], errors="raise")
    if (
        out["date"].isna().any()
        or out["date"].duplicated().any()
        or not out["date"].is_monotonic_increasing
    ):
        raise ValueError("Dates must be non-missing, unique, and strictly chronological.")
    for col in required_cols:
        if col == "date":
            continue
        out[col] = pd.to_numeric(out[col], errors="raise").astype(float)
        if not np.isfinite(out[col]).all():
            raise ValueError(f"Column {col!r} contains non-finite values.")
        if col in positive_cols and out[col].le(0).any():
            raise ValueError(f"Column {col!r} must be strictly positive.")
    return out.reset_index(drop=True)


def align_series_past_only(
    target_dates: pd.Series,
    source_dates: pd.Series,
    values: pd.Series,
    lag_days: int = 0,
) -> tuple[pd.Series, pd.DataFrame]:
    """Align a possibly lower-frequency series onto target_dates without lookahead.

    Each source observation becomes available on `source_date + pd.Timedelta(days=lag_days)`.
    For each target date `t`, the aligned value is the latest available observation `<= t`.
    """
    if lag_days < 0:
        raise ValueError("lag_days must be non-negative.")
    tgt = pd.DataFrame({"target_date": pd.to_datetime(target_dates)})
    src = pd.DataFrame(
        {
            "source_date": pd.to_datetime(source_dates),
            "available_date": pd.to_datetime(source_dates) + pd.Timedelta(days=lag_days),
            "value": pd.to_numeric(values, errors="coerce"),
        }
    ).dropna(subset=["available_date", "value"])
    src = src.sort_values("available_date").drop_duplicates("available_date", keep="last")
    if src.empty:
        raise ValueError("Source series has no valid observations to align.")

    merged = pd.merge_asof(
        tgt.sort_values("target_date"),
        src,
        left_on="target_date",
        right_on="available_date",
        direction="backward",
    )
    if merged["value"].isna().any():
        first_avail = src["available_date"].iloc[0]
        raise ValueError(
            f"Target dates precede earliest available lagged observation ({first_avail.date()})."
        )
    merged["staleness_days"] = (merged["target_date"] - merged["available_date"]).dt.days
    return merged["value"].reset_index(drop=True), merged[
        ["target_date", "source_date", "available_date", "staleness_days", "value"]
    ]


def extract_univariate_snapshot(notebook_path: Path) -> pd.DataFrame:
    """Extract full SNAPSHOT_RECORDS from USD_THB_Univariate.ipynb."""
    nb = json.loads(notebook_path.read_text(encoding="utf-8"))
    for cell in nb["cells"]:
        src = "".join(cell.get("source", []))
        if "SNAPSHOT_RECORDS" in src:
            tree = ast.parse(src)
            for node in tree.body:
                if (
                    isinstance(node, ast.Assign)
                    and len(node.targets) == 1
                    and isinstance(node.targets[0], ast.Name)
                    and node.targets[0].id == "SNAPSHOT_RECORDS"
                ):
                    records = ast.literal_eval(node.value)
                    df = pd.DataFrame(records, columns=UNIVARIATE_COLS)
                    return validate_fx_frame(df, UNIVARIATE_COLS, positive_cols=("usd_thb",))
    raise ValueError(f"SNAPSHOT_RECORDS not found in {notebook_path}")


def load_univariate(csv_path: Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    return validate_fx_frame(df, UNIVARIATE_COLS, positive_cols=("usd_thb",))


def load_multivariate(csv_path: Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    return validate_fx_frame(
        df,
        MULTIVARIATE_COLS,
        positive_cols=("usd_thb", "brent_close", "vix_close"),
    )


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()
```

Create `scripts/build_datasets.py`:

```python
"""Build reproducible univariate and multivariate CSV snapshots in data/."""

from __future__ import annotations

import argparse

from usd_thb_forecasting.config import default_paths
from usd_thb_forecasting.data import extract_univariate_snapshot


def main() -> None:
    parser = argparse.ArgumentParser(description="Build USD/THB datasets.")
    parser.add_argument("--univariate-only", action="store_true")
    args = parser.parse_args()

    paths = default_paths()
    paths.univariate_csv.parent.mkdir(parents=True, exist_ok=True)
    uni = extract_univariate_snapshot(paths.root / "USD_THB_Univariate.ipynb")
    uni.to_csv(paths.univariate_csv, index=False)
    print(f"Wrote {paths.univariate_csv} ({len(uni)} rows)")


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Run extraction & verify tests pass**

Run: `python3 scripts/build_datasets.py --univariate-only && pytest tests/test_data_alignment.py -v`
Expected: `Wrote data/usd_thb_univariate.csv (3688 rows)` and PASS (3 tests passed)

- [ ] **Step 5: Commit**

```bash
git add src/usd_thb_forecasting/data.py scripts/build_datasets.py data/usd_thb_univariate.csv tests/test_data_alignment.py
git commit -m "feat: add leakage-safe data alignment and extract full univariate history"
```

---

### Task 3: Extended 2012–2026 Multivariate Dataset Builder & Manifest

**Files:**
- Modify: `scripts/build_datasets.py`
- Create: `data/usd_thb_multivariate.csv`
- Create: `data/manifest.json`
- Modify: `tests/test_data_alignment.py`

**Interfaces:**
- Consumes: `align_series_past_only`, `validate_fx_frame`, `file_sha256`, `load_multivariate` from `usd_thb_forecasting.data`, `PublicationLagConfig` from `usd_thb_forecasting.config`
- Produces:
  - `build_multivariate_frame(uni: pd.DataFrame, fred_brent: pd.DataFrame, fred_vix: pd.DataFrame, bis_th_rate: pd.DataFrame, bis_us_rate: pd.DataFrame, bis_th_cpi: pd.DataFrame, bis_us_cpi: pd.DataFrame, lag_cfg: PublicationLagConfig) -> tuple[pd.DataFrame, dict]`

- [ ] **Step 1: Write failing test for `build_multivariate_frame` and multivariate CSV**

Append to `tests/test_data_alignment.py`:

```python
from usd_thb_forecasting.config import PublicationLagConfig
from usd_thb_forecasting.data import load_multivariate


def test_multivariate_snapshot_covers_full_2012_2026_span() -> None:
    df = load_multivariate(Path("data/usd_thb_multivariate.csv"))
    assert len(df) == 3688
    assert df["date"].iloc[0] == pd.Timestamp("2012-01-03")
    assert df["date"].iloc[-1] == pd.Timestamp("2026-09-30")
    assert df[["rate_diff", "inflation_diff", "brent_close", "vix_close"]].notna().all().all()
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_data_alignment.py::test_multivariate_snapshot_covers_full_2012_2026_span -v`
Expected: FAIL with `FileNotFoundError`

- [ ] **Step 3: Implement FRED + BIS multivariate fetcher & lag-safe builder in `scripts/build_datasets.py`**

Update `scripts/build_datasets.py` to fetch:
- FRED `DCOILBRENTEU` (`https://fred.stlouisfed.org/graph/fredgraph.csv?id=DCOILBRENTEU`) -> `brent_close` (`lag_days=0`, past-only `ffill`)
- FRED `VIXCLS` (`https://fred.stlouisfed.org/graph/fredgraph.csv?id=VIXCLS`) -> `vix_close` (`lag_days=0`, past-only `ffill`)
- BIS daily policy rates `WS_CBPOL/D.TH` & `WS_CBPOL/D.US` (`https://stats.bis.org/api/v1/data/WS_CBPOL/D.TH?format=csv`, `.../D.US?format=csv`) -> `rate_diff = TH - US` (`lag_days=lag_cfg.rate_lag_days`, default `0`)
- BIS monthly CPI `WS_LONG_CPI/M.TH.628` & `WS_LONG_CPI/M.US.628` -> YoY % inflation `100 * (CPI_t / CPI_{t-12} - 1)` -> `inflation_diff = TH_YoY - US_YoY` (`lag_days=lag_cfg.cpi_lag_days`, default `45` calendar days from month-start `YYYY-MM-01`)
- Reconcile overlapping `2024-01-02 .. 2026-09-30` values against `USD_THB_Multivariate.ipynb` `SNAPSHOT_RECORDS` and record correlation, mean absolute difference, SHA-256 checksums, and exact source URLs in `data/manifest.json`.

- [ ] **Step 4: Run builder & verify tests**

Run: `python3 scripts/build_datasets.py`
Run: `pytest tests/test_data_alignment.py -v`
Expected: `data/usd_thb_multivariate.csv` (3688 rows), `data/manifest.json` written, PASS (4 tests passed).

- [ ] **Step 5: Commit**

```bash
git add scripts/build_datasets.py data/usd_thb_multivariate.csv data/manifest.json tests/test_data_alignment.py
git commit -m "feat: build 2012-2026 multivariate dataset with publication-lag audit"
```

---

### Task 4: EDA & Stationarity Module + Notebook Sections 1–2

**Files:**
- Create: `src/usd_thb_forecasting/eda.py`
- Create: `USD_THB_Forecasting.ipynb` (Sections 1–2: Setup/Data Audit + EDA/Regime & Stationarity Analysis)
- Test: `tests/test_eda.py`

**Interfaces:**
- Consumes: `load_univariate`, `load_multivariate` from `usd_thb_forecasting.data`
- Produces:
  - `yearly_regime_summary(df: pd.DataFrame) -> pd.DataFrame`
  - `stationarity_report(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame`
  - `rolling_macro_correlations(df: pd.DataFrame, window: int = 126) -> pd.DataFrame`

- [ ] **Step 1: Write failing test for EDA functions**

Create `tests/test_eda.py`:

```python
from pathlib import Path

from usd_thb_forecasting.data import load_multivariate
from usd_thb_forecasting.eda import rolling_macro_correlations, stationarity_report, yearly_regime_summary


def test_yearly_regime_summary_and_stationarity() -> None:
    df = load_multivariate(Path("data/usd_thb_multivariate.csv"))
    yearly = yearly_regime_summary(df)
    assert {"year", "n_obs", "mean_usd_thb", "ret_std_pct"}.issubset(yearly.columns)
    assert yearly["year"].min() == 2012
    assert yearly["year"].max() == 2026

    stat = stationarity_report(df, ["usd_thb", "rate_diff", "inflation_diff", "brent_close", "vix_close"])
    assert {"series", "transform", "adf_pvalue", "kpss_pvalue"}.issubset(stat.columns)
    assert len(stat) == 10

    corr = rolling_macro_correlations(df, window=126)
    assert not corr.dropna().empty
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_eda.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'usd_thb_forecasting.eda'`

- [ ] **Step 3: Implement `src/usd_thb_forecasting/eda.py` and Sections 1–2 of `USD_THB_Forecasting.ipynb`**

Implement `yearly_regime_summary`, `stationarity_report` (using `statsmodels.tsa.stattools.adfuller` and `kpss` on levels and first differences / log returns), and `rolling_macro_correlations` (on `usd_thb` log returns vs macro changes/levels). Build `USD_THB_Forecasting.ipynb` Sections 1–2 (local/Colab setup, manifest & lag audit, yearly regime table & plots, ADF/KPSS stationarity table, ACF/PACF plots, rolling correlation plots, and economic interpretation).

- [ ] **Step 4: Run tests & execute notebook Sections 1–2**

Run: `pytest -v`
Run: execute `USD_THB_Forecasting.ipynb` cleanly and save outputs.
Expected: All tests pass and notebook executes with zero errors.

- [ ] **Step 5: Commit & STOP for User Decision Gate**

```bash
git add src/usd_thb_forecasting/eda.py tests/test_eda.py USD_THB_Forecasting.ipynb
git commit -m "feat: add EDA/stationarity module and notebook sections 1-2"
```

Present the real EDA findings in Thai and **ask the user** to decide:
1. Rolling estimation window size (`W`)
2. Walk-Forward CV fold boundaries, Untouched Holdout (`H1`), `refit_every`, and forecast horizons
3. Feature set & target choices for Phase 2.
