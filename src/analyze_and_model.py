"""Statistical testing, baseline comparison, and regression modeling for sensor logs."""

from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import root_mean_squared_error, mean_absolute_error, r2_score

from data_pipeline import run_pipeline

RANDOM_SEED = 42
FIGURES_DIR = Path(__file__).resolve().parent.parent / "outputs" / "figures"
REPORTS_DIR = Path(__file__).resolve().parent.parent / "outputs" / "reports"


def detect_iqr_outliers(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    rows = []
    for col in columns:
        q1 = df[col].quantile(0.25)
        q3 = df[col].quantile(0.75)
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        count = int(((df[col] < lower) | (df[col] > upper)).sum())
        rows.append(
            {
                "variable": col,
                "q1": round(float(q1), 2),
                "q3": round(float(q3), 2),
                "iqr": round(float(iqr), 2),
                "lower_fence": round(float(lower), 2),
                "upper_fence": round(float(upper), 2),
                "outlier_count": count,
                "outlier_pct": round(100.0 * count / len(df), 2),
            }
        )
    return pd.DataFrame(rows)


def generate_charts(df: pd.DataFrame, figures_dir: Path = FIGURES_DIR) -> None:
    figures_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", palette="deep")

    # Chart 1: Monthly average temperature and total rainfall
    monthly = df.groupby("month", as_index=False).agg(
        mean_temp=("temperature_2m_c", "mean"),
        total_precip=("precipitation_mm", "sum"),
    )
    fig, ax1 = plt.subplots(figsize=(9, 4.8))
    ax2 = ax1.twinx()
    ax2.bar(monthly["month"], monthly["total_precip"], color="#9ecae1", alpha=0.65, label="Total Precipitation (mm)")
    ax1.plot(monthly["month"], monthly["mean_temp"], color="#d95f02", marker="o", linewidth=2.4, label="Mean Temp (°C)")
    ax1.set_title("Monthly Mean Temperature & Total Precipitation (2025)", fontsize=13, fontweight="bold")
    ax1.set_xlabel("Month (2025)")
    ax1.set_ylabel("Mean Temperature (°C)", color="#d95f02")
    ax2.set_ylabel("Total Precipitation (mm)", color="#3182bd")
    ax1.set_xticks(range(1, 13))
    fig.tight_layout()
    fig.savefig(figures_dir / "01_monthly_temp_precip.png", dpi=160)
    plt.close(fig)

    # Chart 2: Relationship between Relative Humidity and Temperature (Two-Variable Relationship)
    fig, ax = plt.subplots(figsize=(8.5, 5))
    sample_df = df.sample(n=min(1500, len(df)), random_state=RANDOM_SEED)
    sns.regplot(
        data=sample_df,
        x="relative_humidity_2m_pct",
        y="temperature_2m_c",
        scatter_kws={"alpha": 0.35, "s": 22, "color": "#2b8cbe"},
        line_kws={"color": "#e34a33", "linewidth": 2.2},
        ax=ax,
    )
    r_val, p_val = stats.pearsonr(df["relative_humidity_2m_pct"], df["temperature_2m_c"])
    p_text = "p < 0.001" if p_val < 0.001 else f"p = {p_val:.3f}"
    ax.set_title(
        f"Air Temperature vs. Relative Humidity (Pearson r = {r_val:.2f}, {p_text})",
        fontsize=12.5,
        fontweight="bold",
    )
    ax.set_xlabel("Relative Humidity at 2m (%)")
    ax.set_ylabel("Air Temperature at 2m (°C)")
    fig.tight_layout()
    fig.savefig(figures_dir / "02_temp_vs_humidity_relationship.png", dpi=160)
    plt.close(fig)

    # Chart 3: Wind Speed Distribution across Weather Categories (ANOVA / Kruskal-Wallis visual)
    order = ["Clear / Mainly Clear", "Partly Cloudy / Overcast", "Drizzle", "Rain"]
    fig, ax = plt.subplots(figsize=(8.5, 5))
    sns.boxplot(
        data=df,
        x="weather_category",
        y="wind_speed_10m_kmh",
        order=order,
        hue="weather_category",
        hue_order=order,
        dodge=False,
        legend=False,
        ax=ax,
        palette="Set2",
    )
    ax.set_title("Wind Speed (10m) by Weather Condition Category", fontsize=12.5, fontweight="bold")
    ax.set_xlabel("Weather Condition Category")
    ax.set_ylabel("Wind Speed at 10m (km/h)")
    fig.tight_layout()
    fig.savefig(figures_dir / "03_wind_speed_by_weather_category.png", dpi=160)
    plt.close(fig)

    # Chart 4: Diurnal (Hourly) Temperature & Apparent Temperature Profile
    hourly = df.groupby("hour", as_index=False).agg(
        temp=("temperature_2m_c", "mean"),
        apparent=("apparent_temperature_c", "mean"),
    )
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    ax.plot(hourly["hour"], hourly["temp"], marker="o", label="Air Temperature (°C)", color="#1b9e77", linewidth=2.2)
    ax.plot(hourly["hour"], hourly["apparent"], marker="s", label="Apparent Heat Index (°C)", color="#7570b3", linewidth=2.2)
    ax.set_title("Average Hourly Temperature vs. Apparent Heat Index (GMT+8)", fontsize=12.5, fontweight="bold")
    ax.set_xlabel("Hour of Day (0–23)")
    ax.set_ylabel("Temperature (°C)")
    ax.set_xticks(range(0, 24, 2))
    ax.legend()
    fig.tight_layout()
    fig.savefig(figures_dir / "04_hourly_diurnal_temperature.png", dpi=160)
    plt.close(fig)


def run_analysis() -> dict:
    _, df = run_pipeline()
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    numeric_cols = [
        "temperature_2m_c",
        "relative_humidity_2m_pct",
        "dew_point_2m_c",
        "apparent_temperature_c",
        "precipitation_mm",
        "pressure_msl_hpa",
        "cloud_cover_pct",
        "wind_speed_10m_kmh",
    ]

    summary_stats = pd.DataFrame(
        {
            "count": df[numeric_cols].count(),
            "mean": df[numeric_cols].mean().round(2),
            "median": df[numeric_cols].median().round(2),
            "std": df[numeric_cols].std().round(2),
            "iqr": (df[numeric_cols].quantile(0.75) - df[numeric_cols].quantile(0.25)).round(2),
            "min": df[numeric_cols].min().round(2),
            "max": df[numeric_cols].max().round(2),
        }
    )
    summary_stats.to_csv(REPORTS_DIR / "summary_statistics.csv")

    outliers_df = detect_iqr_outliers(df, numeric_cols)
    outliers_df.to_csv(REPORTS_DIR / "iqr_outliers_report.csv", index=False)

    # Statistical Test: Compare wind speed across the 4 weather categories
    groups = [g["wind_speed_10m_kmh"].values for _, g in df.groupby("weather_category")]
    f_stat, anova_p = stats.f_oneway(*groups)
    kw_stat, kw_p = stats.kruskal(*groups)

    # Prediction Model: Predict air temperature without leakage variables (exclude dew_point & apparent_temp)
    feature_cols = [
        "relative_humidity_2m_pct",
        "pressure_msl_hpa",
        "cloud_cover_pct",
        "wind_speed_10m_kmh",
        "hour",
        "month",
    ]
    target_col = "temperature_2m_c"

    X = df[feature_cols]
    y = df[target_col]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=RANDOM_SEED
    )

    # Baseline: always predict training mean
    baseline_pred = np.full(shape=len(y_test), fill_value=y_train.mean())
    baseline_rmse = float(root_mean_squared_error(y_test, baseline_pred))
    baseline_mae = float(mean_absolute_error(y_test, baseline_pred))

    # Model 1: Linear Regression
    lr = LinearRegression()
    lr.fit(X_train, y_train)
    lr_pred = lr.predict(X_test)
    lr_rmse = float(root_mean_squared_error(y_test, lr_pred))
    lr_mae = float(mean_absolute_error(y_test, lr_pred))
    lr_r2 = float(r2_score(y_test, lr_pred))

    # Model 2: Random Forest Regressor (max_depth=10 to limit overfitting)
    rf = RandomForestRegressor(n_estimators=100, max_depth=10, random_state=RANDOM_SEED)
    rf.fit(X_train, y_train)
    rf_train_rmse = float(root_mean_squared_error(y_train, rf.predict(X_train)))
    rf_pred = rf.predict(X_test)
    rf_rmse = float(root_mean_squared_error(y_test, rf_pred))
    rf_mae = float(mean_absolute_error(y_test, rf_pred))
    rf_r2 = float(r2_score(y_test, rf_pred))

    generate_charts(df, figures_dir=FIGURES_DIR)

    results = {
        "rows_cleaned": int(len(df)),
        "columns_cleaned": int(df.shape[1]),
        "anova_wind_by_weather": {"F": round(float(f_stat), 4), "p_value": float(anova_p)},
        "kruskal_wind_by_weather": {"H": round(float(kw_stat), 4), "p_value": float(kw_p)},
        "modeling_target": target_col,
        "features_used": feature_cols,
        "baseline_mean_c": round(float(y_train.mean()), 2),
        "baseline_test_rmse": round(baseline_rmse, 4),
        "baseline_test_mae": round(baseline_mae, 4),
        "linear_regression": {
            "test_rmse": round(lr_rmse, 4),
            "test_mae": round(lr_mae, 4),
            "test_r2": round(lr_r2, 4),
        },
        "random_forest": {
            "train_rmse": round(rf_train_rmse, 4),
            "test_rmse": round(rf_rmse, 4),
            "test_mae": round(rf_mae, 4),
            "test_r2": round(rf_r2, 4),
        },
    }
    (REPORTS_DIR / "analysis_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results


if __name__ == "__main__":
    summary = run_analysis()
    print(json.dumps(summary, indent=2))
