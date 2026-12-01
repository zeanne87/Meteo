"""Data loading, cleaning, and feature engineering pipeline for hourly sensor logs."""

from pathlib import Path
import pandas as pd

RAW_DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "raw" / "sensor logs of ships.csv"
CLEANED_DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "cleaned" / "cleaned_sensor_logs.csv"

WMO_CODE_LABELS = {
    0: "Clear sky",
    1: "Mainly clear",
    2: "Partly cloudy",
    3: "Overcast",
    51: "Light drizzle",
    53: "Moderate drizzle",
    55: "Dense drizzle",
    61: "Slight rain",
    63: "Moderate rain",
    65: "Heavy rain",
}


def map_weather_category(code: int) -> str:
    if code in (0, 1):
        return "Clear / Mainly Clear"
    if code in (2, 3):
        return "Partly Cloudy / Overcast"
    if code in (51, 53, 55):
        return "Drizzle"
    return "Rain"


def map_time_of_day(hour: int) -> str:
    if 6 <= hour < 12:
        return "Morning (06-11)"
    if 12 <= hour < 18:
        return "Afternoon (12-17)"
    if 18 <= hour < 24:
        return "Evening (18-23)"
    return "Night (00-05)"


def load_raw_data(csv_path: Path = RAW_DATA_PATH) -> tuple[dict, pd.DataFrame]:
    """Read the 2-line location header and the 8,760-row hourly sensor table."""
    meta_df = pd.read_csv(csv_path, nrows=1)
    metadata = meta_df.iloc[0].to_dict()
    df = pd.read_csv(csv_path, skiprows=3)
    return metadata, df


def clean_sensor_data(metadata: dict, raw_df: pd.DataFrame) -> pd.DataFrame:
    """Standardize column names, parse timestamps, check duplicates/nulls, and engineer categories."""
    df = raw_df.copy()
    df = df.rename(
        columns={
            "temperature_2m (°C)": "temperature_2m_c",
            "relative_humidity_2m (%)": "relative_humidity_2m_pct",
            "dew_point_2m (°C)": "dew_point_2m_c",
            "apparent_temperature (°C)": "apparent_temperature_c",
            "precipitation (mm)": "precipitation_mm",
            "rain (mm)": "rain_mm",
            "weather_code (wmo code)": "weather_code",
            "pressure_msl (hPa)": "pressure_msl_hpa",
            "cloud_cover (%)": "cloud_cover_pct",
            "wind_speed_10m (km/h)": "wind_speed_10m_kmh",
            "wind_direction_10m (°)": "wind_direction_10m_deg",
        }
    )

    # 1. Parse timestamps and sort chronologically
    df["time"] = pd.to_datetime(df["time"])
    df = df.sort_values("time").reset_index(drop=True)

    # 2. Remove exact duplicates if any exist
    df = df.drop_duplicates().reset_index(drop=True)

    # 3. Drop redundant rain_mm column (100% identical to precipitation_mm across all 8,760 rows)
    if "rain_mm" in df.columns and (df["precipitation_mm"] == df["rain_mm"]).all():
        df = df.drop(columns=["rain_mm"])

    # 4. Attach station coordinates from the file header so every row is self-contained
    df["latitude"] = float(metadata["latitude"])
    df["longitude"] = float(metadata["longitude"])
    df["elevation_m"] = float(metadata["elevation"])

    # 5. Engineer categorical and temporal features for statistical grouping and modeling
    df["month"] = df["time"].dt.month
    df["hour"] = df["time"].dt.hour
    df["time_of_day"] = df["hour"].apply(map_time_of_day)
    df["weather_label"] = df["weather_code"].map(WMO_CODE_LABELS).fillna("Other")
    df["weather_category"] = df["weather_code"].apply(map_weather_category)
    df["is_raining"] = (df["precipitation_mm"] > 0).astype(int)

    return df


def run_pipeline(
    raw_path: Path = RAW_DATA_PATH,
    cleaned_path: Path = CLEANED_DATA_PATH,
) -> tuple[dict, pd.DataFrame]:
    metadata, raw_df = load_raw_data(raw_path)
    cleaned_df = clean_sensor_data(metadata, raw_df)
    cleaned_path.parent.mkdir(parents=True, exist_ok=True)
    cleaned_df.to_csv(cleaned_path, index=False)
    return metadata, cleaned_df


if __name__ == "__main__":
    meta, cleaned = run_pipeline()
    print(f"Saved cleaned dataset to {CLEANED_DATA_PATH} with shape {cleaned.shape}")
