"""
main.py
-------
FastAPI backend for the live Dhaka + Chattogram traffic jam predictor.

- Loads `traffic_model.joblib` once at startup.
- `/predict-live` reads the current time in Asia/Dhaka (one timezone for all of
  Bangladesh), fetches live weather from Open-Meteo separately for each city, and uses
  the Random Forest model to predict the current jam percentage and the next 1-hour
  forecast for every area. The response is grouped by city.
- `/` serves `index.html`.

No database is used. The only in-memory state is a 5-minute weather cache per city.
"""

import asyncio
import logging
import time
from contextlib import asynccontextmanager
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import httpx
import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, JSONResponse

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("dhaka_traffic")

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "traffic_model.joblib"
INDEX_PATH = BASE_DIR / "index.html"

# Bangladesh has a single timezone, so both cities share the same clock.
DHAKA_TZ = ZoneInfo("Asia/Dhaka")

# City slugs must match the "city" values stored in the model bundle by train_model.py.
CITIES: dict[str, dict[str, Any]] = {
    "dhaka": {"name": "Dhaka", "lat": 23.8103, "lon": 90.4125},
    "chattogram": {"name": "Chattogram", "lat": 22.3569, "lon": 91.7832},
}

OPEN_METEO_URL = "https://api.open-meteo.com/v1/forecast"
WEATHER_TIMEOUT_SECONDS = 8.0
WEATHER_CACHE_TTL_SECONDS = 300

# Forecast vs current difference (in jam-percentage points) below which the trend is "steady".
TREND_THRESHOLD = 3.0

DAY_NAMES = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]

# WMO weather codes that mean some form of rain (drizzle, rain, showers, thunderstorm).
RAIN_WEATHER_CODES = set(range(51, 68)) | set(range(80, 83)) | {95, 96, 99}

WMO_DESCRIPTIONS = {
    0: "Clear sky",
    1: "Mostly clear",
    2: "Partly cloudy",
    3: "Overcast",
    45: "Fog",
    48: "Freezing fog",
    51: "Light drizzle",
    53: "Drizzle",
    55: "Heavy drizzle",
    56: "Freezing drizzle",
    57: "Heavy freezing drizzle",
    61: "Light rain",
    63: "Rain",
    65: "Heavy rain",
    66: "Freezing rain",
    67: "Heavy freezing rain",
    71: "Light snow",
    73: "Snow",
    75: "Heavy snow",
    77: "Snow grains",
    80: "Light rain showers",
    81: "Rain showers",
    82: "Violent rain showers",
    85: "Snow showers",
    86: "Heavy snow showers",
    95: "Thunderstorm",
    96: "Thunderstorm with hail",
    99: "Severe thunderstorm with hail",
}

# Module-level state: loaded model bundle and one short-lived weather cache per city.
state: dict[str, Any] = {"bundle": None}
weather_cache: dict[str, dict[str, Any]] = {
    slug: {"data": None, "fetched_at": 0.0} for slug in CITIES
}


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the trained model once and make sure it knows about every configured city."""
    if not MODEL_PATH.exists():
        raise RuntimeError(
            f"Model file not found at {MODEL_PATH}. Run `python train_model.py` first."
        )
    bundle = joblib.load(MODEL_PATH)

    # An older model (single city) has no "city" field. Fail early with a clear message.
    cities_in_model = {a.get("city") for a in bundle["areas"]}
    missing = set(CITIES) - cities_in_model
    unknown = cities_in_model - set(CITIES)
    if missing or unknown:
        raise RuntimeError(
            "traffic_model.joblib does not match the configured cities "
            f"(missing: {sorted(missing)}, unknown: {sorted(map(str, unknown))}). "
            "Run `python train_model.py` again."
        )

    # Small batch predictions are faster without thread-pool overhead.
    bundle["model"].n_jobs = 1
    state["bundle"] = bundle
    logger.info("Model loaded with %d areas across %d cities.", len(bundle["areas"]), len(CITIES))
    yield
    state["bundle"] = None


app = FastAPI(title="Bangladesh Live Traffic Predictor", lifespan=lifespan)


def classify_level(jam: float) -> str:
    """Map a jam percentage to the colour bucket used by the frontend."""
    if jam < 40:
        return "low"
    if jam <= 70:
        return "moderate"
    return "high"


def describe_weather(code: int | None, is_rainy: bool) -> str:
    """Return a human-readable weather label."""
    if code is not None and code in WMO_DESCRIPTIONS:
        return WMO_DESCRIPTIONS[code]
    return "Rain" if is_rainy else "Unknown"


async def fetch_live_weather(slug: str) -> dict[str, Any]:
    """
    Fetch current weather for one city from Open-Meteo.
    Falls back to that city's last cached value, then to a safe default, if the API fails.
    One city failing never affects the other.
    """
    city = CITIES[slug]
    cache = weather_cache[slug]
    now = time.monotonic()
    cached = cache["data"]
    if cached is not None and (now - cache["fetched_at"]) < WEATHER_CACHE_TTL_SECONDS:
        return {**cached, "source": "cached"}

    params = {
        "latitude": city["lat"],
        "longitude": city["lon"],
        "current": "temperature_2m,precipitation,rain,showers,weather_code",
        "timezone": "Asia/Dhaka",
    }
    try:
        async with httpx.AsyncClient(timeout=WEATHER_TIMEOUT_SECONDS) as client:
            response = await client.get(OPEN_METEO_URL, params=params)
            response.raise_for_status()
            current = response.json()["current"]

        code = current.get("weather_code")
        code = int(code) if code is not None else None
        precipitation = float(current.get("precipitation") or 0.0)
        rain = float(current.get("rain") or 0.0)
        showers = float(current.get("showers") or 0.0)
        temperature = current.get("temperature_2m")

        is_rainy = (
            precipitation > 0.0
            or rain > 0.0
            or showers > 0.0
            or (code is not None and code in RAIN_WEATHER_CODES)
        )
        data = {
            "temperature_c": round(float(temperature), 1) if temperature is not None else None,
            "precipitation_mm": round(max(precipitation, rain + showers), 2),
            "is_rainy": bool(is_rainy),
            "condition": describe_weather(code, bool(is_rainy)),
        }
        cache["data"] = data
        cache["fetched_at"] = now
        return {**data, "source": "live"}
    except (httpx.HTTPError, KeyError, ValueError, TypeError) as exc:
        logger.warning("Open-Meteo request failed for %s: %s", city["name"], exc)
        if cached is not None:
            return {**cached, "source": "stale"}
        return {
            "temperature_c": None,
            "precipitation_mm": 0.0,
            "is_rainy": False,
            "condition": "Weather unavailable",
            "source": "fallback",
        }


def _time_context(ts: datetime, bundle: dict[str, Any]) -> tuple[int, int, bool, bool]:
    """Return (hour, day_of_week, is_weekend, is_rush_hour) for a Dhaka-timezone timestamp."""
    hour = ts.hour
    day_of_week = ts.weekday()  # Monday=0 ... Friday=4, Saturday=5, Sunday=6
    is_weekend = day_of_week in bundle["weekend_days"]
    rush_key = "weekend" if is_weekend else "weekday"
    is_rush_hour = hour in bundle["rush_hours"][rush_key]
    return hour, day_of_week, is_weekend, is_rush_hour


def predict_current_and_next(
    now: datetime, rainy_by_city: dict[str, bool]
) -> tuple[list[float], list[float], bool, bool]:
    """
    One batched model call for all areas of all cities, at `now` and at `now + 1 hour`.
    Each area uses the rain status of its own city. Adding a real timedelta handles
    midnight correctly (hour 23 -> hour 0 of the next day, which also moves the weekday).
    """
    bundle = state["bundle"]
    if bundle is None:
        raise HTTPException(status_code=503, detail="Model is not loaded.")

    areas = bundle["areas"]
    area_codes = bundle["area_encoder"].transform([a["name"] for a in areas])
    rain_flags = [int(rainy_by_city[a["city"]]) for a in areas]

    def build_features(ts: datetime) -> pd.DataFrame:
        hour, day_of_week, _, is_rush_hour = _time_context(ts, bundle)
        return pd.DataFrame(
            {
                "area_encoded": area_codes,
                "hour": hour,
                "day_of_week": day_of_week,
                "is_rainy": rain_flags,
                "is_rush_hour": int(is_rush_hour),
            }
        )[bundle["feature_columns"]]

    next_hour_time = now + timedelta(hours=1)
    features = pd.concat([build_features(now), build_features(next_hour_time)], ignore_index=True)
    predictions = bundle["model"].predict(features).clip(0.0, 100.0)

    count = len(areas)
    current_preds = [round(float(v), 1) for v in predictions[:count]]
    next_preds = [round(float(v), 1) for v in predictions[count:]]
    _, _, is_weekend, is_rush_hour = _time_context(now, bundle)
    return current_preds, next_preds, is_weekend, is_rush_hour


def compute_trend(forecast: float, current: float) -> str:
    """Compare the +1 hour forecast with the current prediction (both from the same model)."""
    difference = forecast - current
    if difference >= TREND_THRESHOLD:
        return "up"
    if difference <= -TREND_THRESHOLD:
        return "down"
    return "steady"


@app.get("/predict-live")
async def predict_live() -> JSONResponse:
    """Current and next-hour jam predictions, grouped by city, using live time and weather."""
    bundle = state["bundle"]
    if bundle is None:
        raise HTTPException(status_code=503, detail="Model is not loaded.")

    now = datetime.now(DHAKA_TZ)

    # Fetch both cities' weather at the same time.
    slugs = list(CITIES)
    weather_list = await asyncio.gather(*(fetch_live_weather(slug) for slug in slugs))
    weather_by_city = dict(zip(slugs, weather_list))

    current_preds, next_preds, is_weekend, is_rush_hour = predict_current_and_next(
        now, {slug: w["is_rainy"] for slug, w in weather_by_city.items()}
    )

    # Group the per-area predictions by city.
    grouped: dict[str, list[dict[str, Any]]] = {slug: [] for slug in slugs}
    for area, current, forecast in zip(bundle["areas"], current_preds, next_preds):
        grouped[area["city"]].append(
            {
                "name": area["name"],
                "lat": area["lat"],
                "lon": area["lon"],
                "jam_percentage": current,
                "level": classify_level(current),
                "predicted_next_hour_jam": forecast,
                "trend": compute_trend(forecast, current),
            }
        )

    cities_payload = {}
    for slug in slugs:
        areas = grouped[slug]
        cities_payload[slug] = {
            "name": CITIES[slug]["name"],
            "center": {"lat": CITIES[slug]["lat"], "lon": CITIES[slug]["lon"]},
            "weather": weather_by_city[slug],
            "average_jam": round(sum(a["jam_percentage"] for a in areas) / len(areas), 1),
            "areas": areas,
        }

    payload = {
        "timestamp": now.isoformat(),
        "time_display": now.strftime("%I:%M:%S %p"),
        "date_display": now.strftime("%d %b %Y"),
        "day_name": DAY_NAMES[now.weekday()],
        "is_weekend": is_weekend,
        "is_rush_hour": is_rush_hour,
        "forecast_for": (now + timedelta(hours=1)).strftime("%I:00 %p"),
        "cities": cities_payload,
    }
    # Live data must never be cached by the browser or a proxy.
    return JSONResponse(content=payload, headers={"Cache-Control": "no-store"})


@app.get("/health")
async def health() -> dict[str, str]:
    """Simple liveness probe for hosting platforms."""
    return {"status": "ok"}


@app.get("/", include_in_schema=False)
async def index() -> FileResponse:
    """Serve the dashboard."""
    if not INDEX_PATH.exists():
        raise HTTPException(status_code=404, detail="index.html not found next to main.py.")
    return FileResponse(INDEX_PATH, media_type="text/html")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("main:app", host="0.0.0.0", port=8000)
