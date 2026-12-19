# Predictive Analytics Using Historical Data

An end-to-end, reproducible Python workflow for cleaning noisy historical time-series data, engineering leak-free predictive features, comparing regression and classical time-series forecasting models, evaluating out-of-sample accuracy, and visualizing future demand trends.

---

## Project Structure

```text
Predictive Analysis/
├── data/
│   ├── raw_historical_data.csv       # Raw historical data (2018–2025) with real-world anomalies
│   └── clean_historical_data.csv     # Cleaned, continuous monthly dataset (generated)
├── outputs/
│   ├── 01_raw_vs_clean_and_decomposition.png
│   ├── 02_test_evaluation_comparison.png
│   ├── 03_residual_diagnostics.png
│   ├── 04_future_forecast_2026.png
│   ├── model_evaluation_metrics.csv
│   ├── expanding_cv_metrics.csv
│   ├── ridge_feature_drivers.csv
│   └── future_forecast_2026.csv
├── src/
│   ├── generate_dataset.py           # Generates historical data with missing values, duplicates & outliers
│   ├── preprocessing.py              # Cleaning, MAD rolling outlier detection, imputation & features
│   ├── models.py                     # Seasonal Naive, Ridge, Detrended RF, Holt-Winters, SARIMA
│   ├── evaluation.py                 # RMSE, MAE, MAPE, R² & expanding-window cross-validation
│   └── visualization.py              # 4 diagnostic & forecasting figures
├── tests/
│   └── test_pipeline.py              # Automated unittest suite
├── main.py                           # End-to-end pipeline entrypoint
└── requirements.txt
```

---

## Key Capabilities & Learning Concepts

### 1. Data Cleaning & Preprocessing (`src/preprocessing.py`)
- **Timestamp & Text Normalization**: Parses mixed date formats (`YYYY-MM-DD`, `YYYY/MM/DD`, whitespace) and standardizes categorical flags (`promo_campaign` → `promo_flag`).
- **Deduplication & Continuous Reindexing**: Removes duplicate timestamps and enforces a gap-free Month-Start (`MS`) index.
- **Trend-Aware Outlier Detection**: Flags domain-invalid negatives and statistical anomalies relative to a centered rolling median using Median Absolute Deviation (MAD), avoiding false positives on upward-trending series.
- **Time-Aware Interpolation & Leak-Free Features**: Imputes missing values with time interpolation and builds deterministic trend (`time_index`, `time_index_sq`), cyclical Fourier terms (`month_sin_1/2`, `month_cos_1/2`), lagged targets (`lag_1`, `lag_2`, `lag_3`, `lag_12`), and strictly shifted rolling statistics (`rolling_mean_3`, `rolling_mean_6`, `rolling_std_3`).

### 2. Regression & Time-Series Models (`src/models.py`)
- **Seasonal Naive Baseline**: Repeats the prior 12-month cycle (`y[t - 12]`) as a mandatory benchmark.
- **Ridge Regression**: Global parametric regression combining polynomial trend, Fourier seasonality, and exogenous drivers (`marketing_spend_k`, `avg_temp_c`, `promo_flag`).
- **Detrended Random Forest (Recursive)**: Removes the quadratic trend first so tree ensembles can extrapolate upward trends cleanly, then predicts detrended residuals step-by-step recursively.
- **Holt-Winters Exponential Smoothing**: Additive trend and 12-month additive seasonality.
- **SARIMA `(0,1,1)(0,1,1)[12]`**: Seasonal ARIMA producing both point forecasts and 95% prediction intervals.

### 3. Evaluation & Diagnostics (`src/evaluation.py`, `src/visualization.py`)
- **Chronological Holdout Split (Last 12 Months)**: Evaluates RMSE, MAE, MAPE (%), and $R^2$ strictly out-of-sample.
- **Expanding-Window Time-Series Cross-Validation**: Averages 6-month forecast errors across multiple historical cutoffs to guard against overfitting to a single test year.

---

## Observed Results (Verified Run)

### Holdout Test Accuracy (2025, 12 Months)

| Model | RMSE | MAE | MAPE (%) | $R^2$ |
| :--- | ---: | ---: | ---: | ---: |
| **SARIMA** | 61.82 | 55.56 | 1.46% | 0.918 |
| **Holt-Winters** | 63.04 | 57.32 | 1.53% | 0.915 |
| **Random Forest (Recursive)** | 79.13 | 71.06 | 1.90% | 0.866 |
| **Ridge Regression** | 96.58 | 77.69 | 2.09% | 0.800 |
| **Seasonal Naive** | 367.95 | 361.48 | 9.45% | -1.900 |

### Expanding-Window Cross-Validation (6-Month Horizon Avg)

| Model | RMSE | MAE | MAPE (%) |
| :--- | ---: | ---: | ---: |
| **Ridge Regression** | 75.22 | 63.67 | 1.85% |
| **SARIMA** | 83.84 | 72.34 | 2.12% |
| **Holt-Winters** | 86.13 | 75.01 | 2.22% |
| **Seasonal Naive** | 381.95 | 373.65 | 10.93% |

---

## Quick Start

```bash
pip install -r requirements.txt
python main.py
python -m unittest discover -s tests -v
```
