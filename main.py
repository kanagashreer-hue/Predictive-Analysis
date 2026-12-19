"""End-to-end runner for Predictive Analytics Using Historical Data.

Executes:
1. Raw dataset loading (generating synthetic historical data if absent)
2. Data cleaning, outlier detection, imputation, and feature engineering
3. Chronological train/test split evaluation (Regression & Time-Series models)
4. Expanding-window time-series cross-validation
5. Full-history refit & 12-month future trend forecast (2026)
6. Artifact export (clean CSV, metric tables, forecast CSV, and 4 figures)
"""

from pathlib import Path
import pandas as pd

from src.evaluation import (
    expanding_window_backtest,
    evaluate_models,
)
from src.generate_dataset import generate_raw_dataset
from src.models import (
    REGRESSION_FEATURES,
    build_future_exogenous_frame,
    run_all_models,
)
from src.preprocessing import load_and_preprocess
from src.visualization import (
    plot_cleaning_and_decomposition,
    plot_future_forecast,
    plot_residual_diagnostics,
    plot_test_comparison,
)


def main() -> None:
    project_root = Path(__file__).resolve().parent
    raw_path = project_root / "data" / "raw_historical_data.csv"
    clean_path = project_root / "data" / "clean_historical_data.csv"
    outputs_dir = project_root / "outputs"
    outputs_dir.mkdir(parents=True, exist_ok=True)

    if not raw_path.exists():
        generate_raw_dataset(raw_path)

    raw_df = pd.read_csv(raw_path)
    clean_df, featured_df, report = load_and_preprocess(raw_path, clean_path)

    print("=== 1. DATA CLEANING REPORT ===")
    for key, val in report.to_dict().items():
        print(f"  {key}: {val}")

    # Chronological holdout split: last 12 months reserved for out-of-sample testing
    test_horizon = 12
    train_df = featured_df.iloc[:-test_horizon].copy()
    test_df = featured_df.iloc[-test_horizon:].copy()

    test_outputs = run_all_models(train_df, test_df)
    metrics_df = evaluate_models(test_df["demand_units"].to_numpy(), test_outputs)
    metrics_df.to_csv(outputs_dir / "model_evaluation_metrics.csv", index=False)

    print("\n=== 2. HOLDOUT TEST SET ACCURACY (LAST 12 MONTHS) ===")
    print(metrics_df.to_string(index=False))

    # Expanding-window cross-validation
    cv_df = expanding_window_backtest(featured_df, initial_train_size=60, horizon=6, step=6)
    cv_df.to_csv(outputs_dir / "expanding_cv_metrics.csv", index=False)
    print("\n=== 3. EXPANDING-WINDOW CROSS-VALIDATION (AVG ACROSS FOLDS) ===")
    print(cv_df.to_string(index=False))

    # Feature driver insights from Ridge Regression (standardized coefficients)
    ridge_pipe = test_outputs["Ridge Regression"]["model"]
    coefs = ridge_pipe.named_steps["ridge"].coef_
    drivers_df = (
        pd.DataFrame({"Feature": REGRESSION_FEATURES, "Std_Coefficient": coefs})
        .assign(Abs_Impact=lambda d: d["Std_Coefficient"].abs())
        .sort_values("Abs_Impact", ascending=False)
        .drop(columns=["Abs_Impact"])
    )
    drivers_df.to_csv(outputs_dir / "ridge_feature_drivers.csv", index=False)
    print("\n=== 4. TOP PREDICTIVE DRIVERS (RIDGE STANDARDIZED COEFFICIENTS) ===")
    print(drivers_df.to_string(index=False))

    # Refit on 100% of historical data and forecast next 12 months (2026)
    future_df = build_future_exogenous_frame(clean_df, horizon=12)
    future_outputs = run_all_models(featured_df, future_df)

    forecast_table = pd.DataFrame({"date": future_df["date"].dt.strftime("%Y-%m-%d")})
    for name, res in future_outputs.items():
        col_slug = name.lower().replace(" ", "_").replace("(", "").replace(")", "").replace("-", "_")
        forecast_table[f"pred_{col_slug}"] = res["preds"].round(2)
    forecast_table["sarima_lower_95"] = future_outputs["SARIMA"]["lower_95"].round(2)
    forecast_table["sarima_upper_95"] = future_outputs["SARIMA"]["upper_95"].round(2)
    forecast_table.to_csv(outputs_dir / "future_forecast_2026.csv", index=False)

    print("\n=== 5. 12-MONTH FUTURE FORECAST SUMMARY (2026) ===")
    print(forecast_table[["date", "pred_ridge_regression", "pred_holt_winters", "pred_sarima", "sarima_lower_95", "sarima_upper_95"]].to_string(index=False))

    # Generate visual diagnostics & forecast plots
    best_model_name = metrics_df.iloc[0]["Model"]
    plot_cleaning_and_decomposition(
        raw_df, clean_df, outputs_dir / "01_raw_vs_clean_and_decomposition.png"
    )
    plot_test_comparison(
        train_df, test_df, test_outputs, metrics_df, outputs_dir / "02_test_evaluation_comparison.png"
    )
    plot_residual_diagnostics(
        test_df,
        best_model_name,
        test_outputs[best_model_name]["preds"],
        outputs_dir / "03_residual_diagnostics.png",
    )
    plot_future_forecast(
        clean_df, future_df, future_outputs, outputs_dir / "04_future_forecast_2026.png"
    )
    print(f"\nSaved all CSV reports and 4 visualization figures to: {outputs_dir}")


if __name__ == "__main__":
    main()
