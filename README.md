# From Question to Insight: 2025 Coastal & Maritime Meteorological Sensor Analysis

A complete, reproducible Python data analytics repository built for **Introduction to Data Analytics — Final Project: From Question to Insight**.

## 1. Dataset Overview & Source
- **Raw File:** `data/raw/sensor logs of ships.csv`
- **Cleaned File:** `data/cleaned/cleaned_sensor_logs.csv`
- **Observation Scope:** **8,760 hourly records** covering all of 2025 (`2025-01-01T00:00` to `2025-12-31T23:00`, `Asia/Manila`, `GMT+8`) at coordinates **`10.29877° N, 123.84886° E`** (elevation `39.0 m`).
- **Source Citation:** Open-Meteo Historical Weather API (`https://open-meteo.com/`), hourly reanalysis/weather station archive.
- **Note on Dataset Structure:** Rows 1–2 contain station coordinates and timezone metadata, Row 3 is blank, and Rows 4–8764 contain the 12 hourly sensor variables.

## 2. Research Questions
1. **Seasonal & Diurnal Cycles:** How do air temperature, apparent heat index, and rainfall behave across months and hours of the day?
2. **Weather Condition Hypothesis Test:** Does 10-meter wind speed differ significantly across weather condition groups (*Clear/Mainly Clear*, *Partly Cloudy/Overcast*, *Drizzle*, and *Rain*)?
3. **Predictive Modeling:** Can we predict hourly air temperature (`temperature_2m_c`) from humidity, sea-level pressure, cloud cover, wind speed, and time features without data leakage?

## 3. Repository Structure
```text
maritime-weather-sensor-analytics/
├── data/
│   ├── raw/
│   │   └── sensor logs of ships.csv          # Original 8,760-hour dataset with 3-line metadata preamble
│   └── cleaned/
│       └── cleaned_sensor_logs.csv           # Standardized schema, engineered categories, deduplicated columns
├── notebooks/
│   └── 01_question_to_insight_analysis.ipynb # Full walkthrough: inspection, cleaning log, EDA, stats, ML model
├── src/
│   ├── data_pipeline.py                      # Reproducible cleaning & feature engineering script
│   └── analyze_and_model.py                  # Statistical tests, baseline comparison, ML training & chart export
├── outputs/
│   ├── figures/                              # Publication-ready PNG charts for presentation slides
│   └── reports/                              # Summary statistics, IQR outlier audit, and model metrics JSON
├── requirements.txt
├── .gitignore
└── README.md
```

## 4. Setup & How to Run from Raw Data to Results
```bash
# 1. Create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate        # On Windows PowerShell: .venv\Scripts\Activate.ps1

# 2. Install pinned dependencies
pip install -r requirements.txt

# 3. Run the cleaning pipeline and full statistical/ML analysis
python src/data_pipeline.py
python src/analyze_and_model.py

# 4. Launch Jupyter Notebook to walk through the analysis
jupyter notebook notebooks/01_question_to_insight_analysis.ipynb
```

## 5. Key Findings Summary
- **Data Quality & Cleaning:** Zero missing values and zero duplicate timestamps across 8,760 hours. `rain (mm)` was dropped because it was 100% identical to `precipitation (mm)`. High wind speeds (up to `42.3 km/h`) and heavy rain spikes (up to `28.2 mm/h`) were retained after IQR auditing because they reflect authentic tropical weather events.
- **Statistical Test (Wind Speed across Weather Groups):** Both parametric One-Way ANOVA ($F = 87.36, p < 0.0001$) and non-parametric Kruskal-Wallis ($H = 235.95, p < 0.0001$) confirm statistically significant differences in wind speed across weather conditions.
- **Temperature Prediction Model (`random_state=42`):**
  - **Mean Baseline:** Test RMSE = `2.15 °C`
  - **Linear Regression:** Test RMSE = `0.65 °C` ($R^2 = 0.91$)
  - **Random Forest Regressor (`max_depth=10`):** Test RMSE = `0.46 °C` ($R^2 = 0.95$), reducing prediction error by **78.6%** over the baseline while preventing data leakage by excluding `apparent_temperature_c` and `dew_point_2m_c`.
