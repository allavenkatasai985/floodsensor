"""
data_preprocessing.py
FloodSense AI - Data Generation & Preprocessing
Upgraded: 10 000 samples, 8 features, seasonal patterns
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import pickle
import os


def generate_dataset(n_samples: int = 10000, random_state: int = 42) -> pd.DataFrame:
    """
    Creates a synthetic environmental dataset with 10 000 samples and
    8 features (added Wind_Speed_kmh, Cloud_Cover_pct, Pressure_hPa).
    Seasonal variation and realistic correlations are baked in.
    """
    np.random.seed(random_state)

    # Base environmental features
    rainfall      = np.random.uniform(0, 300, n_samples)
    temperature   = np.random.uniform(10, 45, n_samples)
    humidity      = np.random.uniform(20, 100, n_samples)
    river_level   = np.random.uniform(0, 15, n_samples)
    soil_moisture = np.random.uniform(0, 100, n_samples)

    # NEW features
    wind_speed    = np.random.uniform(0, 120, n_samples)       # km/h
    cloud_cover   = np.random.uniform(0, 100, n_samples)       # %
    pressure      = np.random.uniform(970, 1030, n_samples)    # hPa (low = stormy)

    # Seasonal factor (month 1-12) – monsoon months weighted higher
    month         = np.random.randint(1, 13, n_samples)
    seasonal_mult = np.where(np.isin(month, [6, 7, 8, 9]), 1.20, 1.0)

    # Flood risk score – weighted combination
    flood_score = (
        0.30 * (rainfall      / 300)  +
        0.25 * (river_level   / 15)   +
        0.18 * (soil_moisture / 100)  +
        0.10 * (humidity      / 100)  +
        0.07 * (wind_speed    / 120)  +
        0.05 * (cloud_cover   / 100)  +
        0.03 * ((1030 - pressure) / 60) +   # low pressure → more risk
        0.02 * (temperature   / 45)
    ) * seasonal_mult

    noise      = np.random.normal(0, 0.04, n_samples)
    flood_risk = (flood_score + noise > 0.52).astype(int)

    df = pd.DataFrame({
        "Rainfall_mm"       : np.round(rainfall,      2),
        "Temperature_C"     : np.round(temperature,   2),
        "Humidity_pct"      : np.round(humidity,       2),
        "River_Level_m"     : np.round(river_level,   2),
        "Soil_Moisture_pct" : np.round(soil_moisture, 2),
        "Wind_Speed_kmh"    : np.round(wind_speed,    2),
        "Cloud_Cover_pct"   : np.round(cloud_cover,   2),
        "Pressure_hPa"      : np.round(pressure,      2),
        "Month"             : month,
        "Flood_Risk"        : flood_risk,
    })

    # Inject ~3 % missing values for realism
    for col in ["Rainfall_mm", "Humidity_pct", "Soil_Moisture_pct", "Wind_Speed_kmh"]:
        mask = np.random.rand(n_samples) < 0.03
        df.loc[mask, col] = np.nan

    return df


FEATURE_COLS = [
    "Rainfall_mm", "Temperature_C", "Humidity_pct",
    "River_Level_m", "Soil_Moisture_pct",
    "Wind_Speed_kmh", "Cloud_Cover_pct", "Pressure_hPa",
]


def preprocess(df: pd.DataFrame):
    print("── Raw dataset shape:", df.shape)
    print("── Missing values:\n", df.isnull().sum(), "\n")

    df.fillna(df.median(numeric_only=True), inplace=True)
    print("✔  Missing values filled with column medians.")

    X = df[FEATURE_COLS]
    y = df["Flood_Risk"]

    scaler    = StandardScaler()
    X_scaled  = scaler.fit_transform(X)
    X_scaled  = pd.DataFrame(X_scaled, columns=FEATURE_COLS)

    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, random_state=42, stratify=y
    )

    print(f"✔  Train samples : {len(X_train)}")
    print(f"✔  Test  samples : {len(X_test)}")
    print(f"✔  Flood cases   : {y.sum()}  ({y.mean()*100:.1f} %)")

    return X_train, X_test, y_train, y_test, scaler, df


def save_artefacts(scaler, df: pd.DataFrame, out_dir: str = "."):
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "scaler.pkl"), "wb") as f:
        pickle.dump(scaler, f)
    df.to_csv(os.path.join(out_dir, "flood_data.csv"), index=False)
    print(f"✔  Scaler saved  → {out_dir}/scaler.pkl")
    print(f"✔  Dataset saved → {out_dir}/flood_data.csv")


if __name__ == "__main__":
    df = generate_dataset()
    X_train, X_test, y_train, y_test, scaler, df_clean = preprocess(df)
    save_artefacts(scaler, df_clean)
    print("\n✅  Preprocessing complete.")
