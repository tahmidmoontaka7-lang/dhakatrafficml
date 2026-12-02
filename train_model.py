"""
train_model.py
--------------
Generates a realistic synthetic traffic dataset for 20 major areas of Dhaka,
trains a Random Forest Regressor and saves everything the API needs
(model, label encoder, area metadata, rush-hour definition) into a single
`traffic_model.joblib` bundle.

Day-of-week convention (same as Python's datetime.weekday()):
    0 = Monday, 1 = Tuesday, 2 = Wednesday, 3 = Thursday,
    4 = Friday (weekend), 5 = Saturday (weekend), 6 = Sunday
"""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

RANDOM_SEED = 42
N_ROWS = 50_000
MODEL_PATH = Path(__file__).resolve().parent / "traffic_model.joblib"

# Bangladesh weekend: Friday (4) and Saturday (5).
WEEKEND_DAYS = [4, 5]

# Hours treated as "rush hour". Weekend mornings are quiet, so only the evening counts.
RUSH_HOURS = {
    "weekday": [8, 9, 10, 17, 18, 19, 20],
    "weekend": [17, 18, 19, 20],
}

FEATURE_COLUMNS = ["area_encoded", "hour", "day_of_week", "is_rainy", "is_rush_hour"]

# name: (latitude, longitude, base_level, morning_weight, evening_weight, rain_sensitivity)
# base_level      -> how congested the area is in general (0-1)
# morning_weight  -> strength of the morning peak (offices / schools)
# evening_weight  -> strength of the evening peak (return trips / shopping)
# rain_sensitivity-> how badly rain / waterlogging hurts this area (0-1)
AREA_CONFIG = {
    "Gulshan":      (23.7925, 90.4143, 0.88, 0.85, 1.00, 0.55),
    "Banani":       (23.7937, 90.4040, 0.84, 0.80, 0.98, 0.50),
    "Mirpur-10":    (23.8069, 90.3687, 0.95, 1.00, 1.00, 0.80),
    "Uttara":       (23.8759, 90.3795, 0.80, 0.95, 0.90, 0.45),
    "Farmgate":     (23.7561, 90.3872, 0.97, 0.95, 1.00, 0.75),
    "Dhanmondi":    (23.7461, 90.3742, 0.86, 0.80, 1.00, 0.60),
    "Motijheel":    (23.7330, 90.4172, 0.92, 1.00, 0.90, 0.85),
    "Jatrabari":    (23.7104, 90.4344, 0.96, 0.90, 0.95, 0.90),
    "Mohakhali":    (23.7781, 90.3987, 0.92, 0.95, 1.00, 0.65),
    "Badda":        (23.7806, 90.4258, 0.85, 0.85, 0.95, 0.60),
    "Shahbagh":     (23.7389, 90.3958, 0.90, 0.90, 0.95, 0.70),
    "Mohammadpur":  (23.7662, 90.3586, 0.86, 0.85, 0.95, 0.80),
    "Rampura":      (23.7614, 90.4251, 0.88, 0.85, 0.95, 0.85),
    "Tejgaon":      (23.7590, 90.3920, 0.87, 0.90, 0.95, 0.60),
    "Malibagh":     (23.7498, 90.4144, 0.84, 0.80, 0.92, 0.78),
    "Kuril":        (23.8211, 90.4210, 0.86, 0.85, 0.95, 0.55),
    "Gabtoli":      (23.7794, 90.3446, 0.84, 0.85, 0.90, 0.70),
    "Sayedabad":    (23.7117, 90.4200, 0.82, 0.80, 0.88, 0.85),
    "Khilgaon":     (23.7510, 90.4290, 0.78, 0.75, 0.85, 0.80),
    "Bashundhara":  (23.8150, 90.4300, 0.75, 0.75, 0.88, 0.45),
}


def gaussian(hour: np.ndarray, center: float, width: float) -> np.ndarray:
    """Smooth bell curve used to model traffic peaks across the day."""
    return np.exp(-0.5 * ((hour - center) / width) ** 2)


def compute_is_rush_hour(hour: np.ndarray, day_of_week: np.ndarray) -> np.ndarray:
    """Vectorised rush-hour flag based on RUSH_HOURS and the weekend definition."""
    is_weekend = np.isin(day_of_week, WEEKEND_DAYS)
    weekday_rush = np.isin(hour, RUSH_HOURS["weekday"])
    weekend_rush = np.isin(hour, RUSH_HOURS["weekend"])
    return np.where(is_weekend, weekend_rush, weekday_rush).astype(int)


def generate_dataset(n_rows: int, rng: np.random.Generator) -> pd.DataFrame:
    """Create the synthetic dataset with a realistic Dhaka traffic pattern."""
    area_names = list(AREA_CONFIG.keys())
    cfg = np.array([AREA_CONFIG[a][2:] for a in area_names])  # level, morning, evening, rain

    area_idx = rng.integers(0, len(area_names), size=n_rows)
    hour = rng.integers(0, 24, size=n_rows)
    day_of_week = rng.integers(0, 7, size=n_rows)
    is_rainy = (rng.random(n_rows) < 0.22).astype(int)
    is_rush_hour = compute_is_rush_hour(hour, day_of_week)

    level = cfg[area_idx, 0]
    morning_w = cfg[area_idx, 1]
    evening_w = cfg[area_idx, 2]
    rain_sens = cfg[area_idx, 3]

    is_friday = day_of_week == 4
    is_saturday = day_of_week == 5
    is_weekend = is_friday | is_saturday

    # Day-type multipliers: Friday is the quietest day, Saturday is moderate.
    morning_scale = np.where(is_friday, 0.10, np.where(is_saturday, 0.30, 1.00))
    midday_scale = np.where(is_friday, 0.45, np.where(is_saturday, 0.70, 1.00))
    evening_scale = np.where(is_friday, 0.60, np.where(is_saturday, 0.80, 1.00))

    # Base daily profile: night floor + morning peak + midday plateau + evening peak.
    night_floor = np.where((hour >= 0) & (hour <= 5), 0.05, 0.10)
    morning_peak = 0.62 * gaussian(hour, 9.0, 1.4) * morning_w * morning_scale
    midday_plateau = 0.34 * gaussian(hour, 13.5, 2.6) * midday_scale
    evening_peak = 0.80 * gaussian(hour, 18.0, 1.8) * evening_w * evening_scale
    late_evening = 0.12 * gaussian(hour, 21.5, 1.5) * np.where(is_weekend, 1.3, 0.8)

    # Friday Jumu'ah prayer: small localized bump just after noon.
    jumuah_bump = np.where(is_friday, 0.10 * gaussian(hour, 13.0, 0.8), 0.0)

    raw = night_floor + morning_peak + midday_plateau + evening_peak + late_evening + jumuah_bump
    jam = 100.0 * level * raw

    # Rain: multiplicative slowdown + flat penalty, both stronger in waterlogging-prone areas.
    rain_multiplier = 1.0 + is_rainy * (0.22 + 0.30 * rain_sens)
    rain_flat = is_rainy * (4.0 + 8.0 * rain_sens)
    jam = jam * rain_multiplier + rain_flat

    # Random noise: heavier noise during rush hour (unpredictable incidents, VIP movement, etc.).
    noise_std = np.where(is_rush_hour == 1, 5.0, 3.0)
    jam = jam + rng.normal(0.0, noise_std)

    jam = np.clip(jam, 0.0, 100.0)

    return pd.DataFrame(
        {
            "area": np.array(area_names)[area_idx],
            "hour": hour,
            "day_of_week": day_of_week,
            "is_rainy": is_rainy,
            "is_rush_hour": is_rush_hour,
            "jam_percentage": np.round(jam, 2),
        }
    )


def main() -> None:
    rng = np.random.default_rng(RANDOM_SEED)

    print(f"Generating {N_ROWS:,} synthetic rows ...")
    df = generate_dataset(N_ROWS, rng)
    print(df.describe().round(2).to_string())

    # Encode the area name into an integer.
    area_encoder = LabelEncoder()
    df["area_encoded"] = area_encoder.fit_transform(df["area"])

    x = df[FEATURE_COLUMNS]
    y = df["jam_percentage"]
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.2, random_state=RANDOM_SEED
    )

    # min_samples_leaf and max_depth keep the saved model small and reduce overfitting to noise.
    model = RandomForestRegressor(
        n_estimators=150,
        max_depth=18,
        min_samples_leaf=5,
        n_jobs=-1,
        random_state=RANDOM_SEED,
    )
    print("Training RandomForestRegressor ...")
    model.fit(x_train, y_train)

    preds = model.predict(x_test)
    print(f"Test MAE: {mean_absolute_error(y_test, preds):.2f} jam-percentage points")
    print(f"Test R2 : {r2_score(y_test, preds):.4f}")

    # Everything the API needs is stored in one bundle so there is no duplicated config.
    bundle = {
        "model": model,
        "area_encoder": area_encoder,
        "feature_columns": FEATURE_COLUMNS,
        "areas": [
            {"name": name, "lat": cfg[0], "lon": cfg[1]} for name, cfg in AREA_CONFIG.items()
        ],
        "weekend_days": WEEKEND_DAYS,
        "rush_hours": RUSH_HOURS,
    }
    joblib.dump(bundle, MODEL_PATH, compress=3)
    size_mb = MODEL_PATH.stat().st_size / (1024 * 1024)
    print(f"Saved model bundle to {MODEL_PATH} ({size_mb:.1f} MB)")


if __name__ == "__main__":
    main()
