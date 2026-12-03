"""
train_model.py
--------------
Generates a realistic synthetic traffic dataset for 35 areas (20 in Dhaka and
15 in Chattogram), trains a Random Forest Regressor and saves everything the API
needs (model, label encoder, area metadata, rush-hour definition) into a single
`traffic_model.joblib` bundle.

Day-of-week convention (same as Python's datetime.weekday()):
    0 = Monday, 1 = Tuesday, 2 = Wednesday, 3 = Thursday,
    4 = Friday (weekend), 5 = Saturday (weekend), 6 = Sunday
"""

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

RANDOM_SEED = 42
N_ROWS = 80_000  # about the same per-area density as 50,000 rows for 20 areas
MODEL_PATH = Path(__file__).resolve().parent / "traffic_model.joblib"

# Bangladesh weekend: Friday (4) and Saturday (5).
WEEKEND_DAYS = [4, 5]

# Hours treated as "rush hour". Weekend mornings are quiet, so only the evening counts.
RUSH_HOURS = {
    "weekday": [8, 9, 10, 17, 18, 19, 20],
    "weekend": [17, 18, 19, 20],
}

FEATURE_COLUMNS = ["area_encoded", "hour", "day_of_week", "is_rainy", "is_rush_hour"]

# Chance that any given hour is rainy in the synthetic data. Chattogram is wetter.
CITY_RAIN_PROBABILITY = {"dhaka": 0.22, "chattogram": 0.30}


def area(
    city: str,
    lat: float,
    lon: float,
    level: float,
    morning: float,
    evening: float,
    rain: float,
    morning_center: float = 9.0,
    evening_center: float = 18.0,
    weekend_boost: float = 1.0,
) -> dict[str, Any]:
    """
    Describe how one area behaves.

    level          -> how congested the area is in general (0-1)
    morning        -> strength of the morning peak (offices / schools)
    evening        -> strength of the evening peak (return trips / shopping)
    rain           -> how badly rain / waterlogging hurts this area (0-1)
    morning_center -> hour of the morning peak (factory zones peak earlier)
    evening_center -> hour of the evening peak (markets peak later)
    weekend_boost  -> multiplier for weekend evenings (beach and market areas get busier)
    """
    return {
        "city": city,
        "lat": lat,
        "lon": lon,
        "level": level,
        "morning": morning,
        "evening": evening,
        "rain": rain,
        "morning_center": morning_center,
        "evening_center": evening_center,
        "weekend_boost": weekend_boost,
    }


AREA_CONFIG: dict[str, dict[str, Any]] = {
    # ----- Dhaka (20 areas) -----
    "Gulshan":      area("dhaka", 23.7925, 90.4143, 0.88, 0.85, 1.00, 0.55),
    "Banani":       area("dhaka", 23.7937, 90.4040, 0.84, 0.80, 0.98, 0.50),
    "Mirpur-10":    area("dhaka", 23.8069, 90.3687, 0.95, 1.00, 1.00, 0.80),
    "Uttara":       area("dhaka", 23.8759, 90.3795, 0.80, 0.95, 0.90, 0.45),
    "Farmgate":     area("dhaka", 23.7561, 90.3872, 0.97, 0.95, 1.00, 0.75),
    "Dhanmondi":    area("dhaka", 23.7461, 90.3742, 0.86, 0.80, 1.00, 0.60),
    "Motijheel":    area("dhaka", 23.7330, 90.4172, 0.92, 1.00, 0.90, 0.85),
    "Jatrabari":    area("dhaka", 23.7104, 90.4344, 0.96, 0.90, 0.95, 0.90),
    "Mohakhali":    area("dhaka", 23.7781, 90.3987, 0.92, 0.95, 1.00, 0.65),
    "Badda":        area("dhaka", 23.7806, 90.4258, 0.85, 0.85, 0.95, 0.60),
    "Shahbagh":     area("dhaka", 23.7389, 90.3958, 0.90, 0.90, 0.95, 0.70),
    "Mohammadpur":  area("dhaka", 23.7662, 90.3586, 0.86, 0.85, 0.95, 0.80),
    "Rampura":      area("dhaka", 23.7614, 90.4251, 0.88, 0.85, 0.95, 0.85),
    "Tejgaon":      area("dhaka", 23.7590, 90.3920, 0.87, 0.90, 0.95, 0.60),
    "Malibagh":     area("dhaka", 23.7498, 90.4144, 0.84, 0.80, 0.92, 0.78),
    "Kuril":        area("dhaka", 23.8211, 90.4210, 0.86, 0.85, 0.95, 0.55),
    "Gabtoli":      area("dhaka", 23.7794, 90.3446, 0.84, 0.85, 0.90, 0.70),
    "Sayedabad":    area("dhaka", 23.7117, 90.4200, 0.82, 0.80, 0.88, 0.85),
    "Khilgaon":     area("dhaka", 23.7510, 90.4290, 0.78, 0.75, 0.85, 0.80),
    "Bashundhara":  area("dhaka", 23.8150, 90.4300, 0.75, 0.75, 0.88, 0.45),
    # ----- Chattogram (15 areas) -----
    # Smaller city than Dhaka, so slightly lower base levels. Port, heavy trucks and
    # low-lying roads make rain / waterlogging a bigger factor in many areas.
    "GEC Circle":          area("chattogram", 22.3586, 91.8213, 0.88, 0.90, 1.00, 0.65, evening_center=18.2),
    "2 No. Gate":          area("chattogram", 22.3633, 91.8340, 0.90, 0.95, 1.00, 0.80),
    "Agrabad":             area("chattogram", 22.3243, 91.8113, 0.93, 1.00, 0.95, 0.85, morning_center=9.5, evening_center=17.5),
    "Chawkbazar":          area("chattogram", 22.3550, 91.8385, 0.92, 0.85, 1.00, 0.88, evening_center=18.5, weekend_boost=1.15),
    "Bahaddarhat":         area("chattogram", 22.3736, 91.8322, 0.94, 0.95, 1.00, 0.85),
    "Muradpur":            area("chattogram", 22.3685, 91.8282, 0.86, 0.90, 0.95, 0.85),
    "New Market":          area("chattogram", 22.3377, 91.8345, 0.85, 0.75, 1.00, 0.75, evening_center=18.8, weekend_boost=1.20),
    "Tigerpass":           area("chattogram", 22.3402, 91.8180, 0.80, 0.85, 0.90, 0.70),
    "Patenga":             area("chattogram", 22.2362, 91.7929, 0.70, 0.55, 0.85, 0.65, evening_center=18.5, weekend_boost=1.90),
    "Halishahar":          area("chattogram", 22.3300, 91.7900, 0.78, 0.85, 0.88, 0.85),
    "Oxygen":              area("chattogram", 22.3828, 91.8097, 0.88, 0.90, 0.95, 0.75),
    "WASA Circle":         area("chattogram", 22.3646, 91.8188, 0.82, 0.85, 0.92, 0.72),
    "Kalurghat":           area("chattogram", 22.3780, 91.8780, 0.74, 0.80, 0.82, 0.60, morning_center=8.5),
    "Kaptai Rastar Matha": area("chattogram", 22.3850, 91.8390, 0.80, 0.85, 0.92, 0.65),
    "CEPZ":                area("chattogram", 22.2930, 91.7950, 0.85, 1.00, 0.95, 0.55, morning_center=7.5, evening_center=17.0),
}


def gaussian(hour: np.ndarray, center: np.ndarray | float, width: float) -> np.ndarray:
    """Smooth bell curve used to model traffic peaks across the day."""
    return np.exp(-0.5 * ((hour - center) / width) ** 2)


def compute_is_rush_hour(hour: np.ndarray, day_of_week: np.ndarray) -> np.ndarray:
    """Vectorised rush-hour flag based on RUSH_HOURS and the weekend definition."""
    is_weekend = np.isin(day_of_week, WEEKEND_DAYS)
    weekday_rush = np.isin(hour, RUSH_HOURS["weekday"])
    weekend_rush = np.isin(hour, RUSH_HOURS["weekend"])
    return np.where(is_weekend, weekend_rush, weekday_rush).astype(int)


def generate_dataset(n_rows: int, rng: np.random.Generator) -> pd.DataFrame:
    """Create the synthetic dataset with a realistic traffic pattern for each area."""
    area_names = list(AREA_CONFIG.keys())

    def column(key: str) -> np.ndarray:
        """Per-area parameter as an array aligned with area_names."""
        return np.array([AREA_CONFIG[name][key] for name in area_names])

    area_idx = rng.integers(0, len(area_names), size=n_rows)
    hour = rng.integers(0, 24, size=n_rows)
    day_of_week = rng.integers(0, 7, size=n_rows)

    # Each city has its own chance of rain.
    rain_probability = np.array(
        [CITY_RAIN_PROBABILITY[AREA_CONFIG[name]["city"]] for name in area_names]
    )[area_idx]
    is_rainy = (rng.random(n_rows) < rain_probability).astype(int)
    is_rush_hour = compute_is_rush_hour(hour, day_of_week)

    level = column("level")[area_idx]
    morning_w = column("morning")[area_idx]
    evening_w = column("evening")[area_idx]
    rain_sens = column("rain")[area_idx]
    morning_center = column("morning_center")[area_idx]
    evening_center = column("evening_center")[area_idx]
    weekend_boost = column("weekend_boost")[area_idx]

    is_friday = day_of_week == 4
    is_saturday = day_of_week == 5
    is_weekend = is_friday | is_saturday

    # Day-type multipliers: Friday is the quietest day, Saturday is moderate.
    morning_scale = np.where(is_friday, 0.10, np.where(is_saturday, 0.30, 1.00))
    midday_scale = np.where(is_friday, 0.45, np.where(is_saturday, 0.70, 1.00))
    evening_scale = np.where(is_friday, 0.60, np.where(is_saturday, 0.80, 1.00))
    # Beach and market areas get extra busy on weekend evenings.
    evening_scale = evening_scale * np.where(is_weekend, weekend_boost, 1.0)

    # Base daily profile: night floor + morning peak + midday plateau + evening peak.
    night_floor = np.where((hour >= 0) & (hour <= 5), 0.05, 0.10)
    morning_peak = 0.62 * gaussian(hour, morning_center, 1.4) * morning_w * morning_scale
    midday_plateau = 0.34 * gaussian(hour, 13.5, 2.6) * midday_scale
    evening_peak = 0.80 * gaussian(hour, evening_center, 1.8) * evening_w * evening_scale
    late_evening = (
        0.12 * gaussian(hour, 21.5, 1.5) * np.where(is_weekend, 1.3 * weekend_boost, 0.8)
    )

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
    # Safety checks: area names must be unique because the encoder works on names.
    assert len(AREA_CONFIG) == len(set(AREA_CONFIG)), "Duplicate area names in AREA_CONFIG"
    city_counts = pd.Series([cfg["city"] for cfg in AREA_CONFIG.values()]).value_counts()
    print("Areas per city:", city_counts.to_dict())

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

    # Per-city accuracy check so one city cannot hide a problem in the other.
    test_cities = df.loc[x_test.index, "area"].map(lambda name: AREA_CONFIG[name]["city"])
    for city in sorted(set(test_cities)):
        mask = (test_cities == city).to_numpy()
        print(f"  {city:<11} MAE: {mean_absolute_error(y_test[mask], preds[mask]):.2f}")

    # Everything the API needs is stored in one bundle so there is no duplicated config.
    bundle = {
        "model": model,
        "area_encoder": area_encoder,
        "feature_columns": FEATURE_COLUMNS,
        "areas": [
            {"name": name, "city": cfg["city"], "lat": cfg["lat"], "lon": cfg["lon"]}
            for name, cfg in AREA_CONFIG.items()
        ],
        "weekend_days": WEEKEND_DAYS,
        "rush_hours": RUSH_HOURS,
    }
    joblib.dump(bundle, MODEL_PATH, compress=3)
    size_mb = MODEL_PATH.stat().st_size / (1024 * 1024)
    print(f"Saved model bundle to {MODEL_PATH} ({size_mb:.1f} MB)")


if __name__ == "__main__":
    main()
