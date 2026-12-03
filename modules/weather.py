"""
Weather and Rainfall Monitoring Module using Open-Meteo Public APIs.

Requires NO API key. Falls back gracefully to clearly labelled sample data
whenever internet access is unavailable, times out, or returns an error.
"""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional

import pandas as pd
import requests

OPEN_METEO_GEOCODE_URL = "https://geocoding-api.open-meteo.com/v1/search"
OPEN_METEO_FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
REQUEST_TIMEOUT_SEC = 6

PRESET_CITIES = [
    {"name": "Mumbai, India", "lat": 19.0760, "lon": 72.8777},
    {"name": "Guwahati, India", "lat": 26.1445, "lon": 91.7362},
    {"name": "Patna, India", "lat": 25.5941, "lon": 85.1376},
    {"name": "Chennai, India", "lat": 13.0827, "lon": 80.2707},
    {"name": "Kochi, India", "lat": 9.9312, "lon": 76.2673},
    {"name": "Dhaka, Bangladesh", "lat": 23.8103, "lon": 90.4125},
    {"name": "Jakarta, Indonesia", "lat": -6.2088, "lon": 106.8456},
    {"name": "Houston, USA", "lat": 29.7604, "lon": -95.3698},
]


def geocode_location(query: str) -> Dict[str, Any]:
    """
    Resolve a city or location name to coordinates and elevation via Open-Meteo Geocoding.
    Returns {'ok': bool, 'results': [...], 'error': str | None}.
    """
    clean_query = (query or "").strip()
    if not clean_query:
        return {"ok": False, "results": [], "error": "Please enter a location name."}

    try:
        resp = requests.get(
            OPEN_METEO_GEOCODE_URL,
            params={"name": clean_query, "count": 5, "language": "en", "format": "json"},
            timeout=REQUEST_TIMEOUT_SEC,
        )
        resp.raise_for_status()
        payload = resp.json()
        results = payload.get("results") or []
        if not results:
            return {
                "ok": False,
                "results": [],
                "error": f"No matching locations found for '{clean_query}'.",
            }
        formatted = [
            {
                "name": item.get("name", clean_query),
                "admin1": item.get("admin1", ""),
                "country": item.get("country", ""),
                "latitude": float(item["latitude"]),
                "longitude": float(item["longitude"]),
                "elevation": item.get("elevation"),
            }
            for item in results
            if "latitude" in item and "longitude" in item
        ]
        return {"ok": True, "results": formatted, "error": None}
    except requests.RequestException as exc:
        return {
            "ok": False,
            "results": [],
            "error": f"Geocoding service unreachable ({type(exc).__name__}). Using fallback/manual coordinates.",
        }
    except (ValueError, KeyError, TypeError) as exc:
        return {
            "ok": False,
            "results": [],
            "error": f"Unexpected geocoding response format ({exc}).",
        }


def fetch_weather_forecast(
    latitude: float,
    longitude: float,
    location_label: str = "Selected Location",
) -> Dict[str, Any]:
    """
    Fetch live current conditions + 72h hourly & 5-day daily forecast from Open-Meteo.
    On any network/API failure, returns clearly marked sample fallback weather data.
    """
    params = {
        "latitude": round(float(latitude), 4),
        "longitude": round(float(longitude), 4),
        "current": "temperature_2m,relative_humidity_2m,precipitation,rain,wind_speed_10m,surface_pressure",
        "hourly": "temperature_2m,relative_humidity_2m,precipitation,rain",
        "daily": "precipitation_sum,rain_sum,temperature_2m_max,temperature_2m_min,precipitation_probability_max",
        "forecast_days": 5,
        "timezone": "auto",
    }

    try:
        resp = requests.get(
            OPEN_METEO_FORECAST_URL,
            params=params,
            timeout=REQUEST_TIMEOUT_SEC,
        )
        resp.raise_for_status()
        data = resp.json()

        current = data.get("current", {})
        hourly = data.get("hourly", {})
        daily = data.get("daily", {})

        hourly_df = pd.DataFrame(
            {
                "time": pd.to_datetime(hourly.get("time", [])),
                "precipitation_mm": hourly.get("precipitation", []),
                "rain_mm": hourly.get("rain", []),
                "temperature_c": hourly.get("temperature_2m", []),
                "humidity_pct": hourly.get("relative_humidity_2m", []),
            }
        )
        if not hourly_df.empty:
            hourly_df = hourly_df.head(72)

        daily_df = pd.DataFrame(
            {
                "date": pd.to_datetime(daily.get("time", [])),
                "precipitation_sum_mm": daily.get("precipitation_sum", []),
                "rain_sum_mm": daily.get("rain_sum", []),
                "temp_max_c": daily.get("temperature_2m_max", []),
                "temp_min_c": daily.get("temperature_2m_min", []),
                "precip_prob_max_pct": daily.get("precipitation_probability_max", []),
            }
        )

        rain_24h = float(hourly_df["precipitation_mm"].head(24).fillna(0).sum()) if not hourly_df.empty else 0.0
        rain_72h = float(hourly_df["precipitation_mm"].head(72).fillna(0).sum()) if not hourly_df.empty else 0.0

        return {
            "is_fallback": False,
            "source": "Open-Meteo Public Weather API (Live, No API Key Required)",
            "error_note": None,
            "location_label": location_label,
            "latitude": float(data.get("latitude", latitude)),
            "longitude": float(data.get("longitude", longitude)),
            "elevation_m": data.get("elevation"),
            "timezone": data.get("timezone", "UTC"),
            "current": {
                "temperature_c": current.get("temperature_2m"),
                "humidity_pct": current.get("relative_humidity_2m"),
                "precipitation_mm": current.get("precipitation"),
                "rain_mm": current.get("rain"),
                "wind_speed_kmh": current.get("wind_speed_10m"),
                "pressure_hpa": current.get("surface_pressure"),
                "observed_at": current.get("time", datetime.utcnow().strftime("%Y-%m-%d %H:%M")),
            },
            "rain_next_24h_mm": round(rain_24h, 1),
            "rain_next_72h_mm": round(rain_72h, 1),
            "hourly_df": hourly_df,
            "daily_df": daily_df,
        }

    except requests.RequestException as exc:
        return _build_fallback_weather(
            latitude=latitude,
            longitude=longitude,
            location_label=location_label,
            reason=f"Open-Meteo API unavailable ({type(exc).__name__})",
        )
    except (ValueError, KeyError, TypeError) as exc:
        return _build_fallback_weather(
            latitude=latitude,
            longitude=longitude,
            location_label=location_label,
            reason=f"Invalid weather API response ({exc})",
        )


def _build_fallback_weather(
    latitude: float,
    longitude: float,
    location_label: str,
    reason: str,
) -> Dict[str, Any]:
    """Generate deterministic, clearly labelled DEMO fallback weather data."""
    now = datetime.now().replace(minute=0, second=0, microsecond=0)
    hours = [now + timedelta(hours=i) for i in range(72)]
    # Deterministic monsoon-like wave pattern seeded gently by coordinates
    phase = abs(float(latitude) + float(longitude)) % 6.28
    hourly_precip: List[float] = []
    hourly_temp: List[float] = []
    hourly_hum: List[float] = []

    import math

    for idx in range(72):
        wave = max(0.0, math.sin(idx / 5.5 + phase) * 4.2 + 1.4)
        hourly_precip.append(round(wave, 1))
        hourly_temp.append(round(27.5 + 3.2 * math.sin((idx - 8) / 3.8), 1))
        hourly_hum.append(round(min(96.0, 74.0 + 12.0 * math.cos(idx / 6.0)), 0))

    hourly_df = pd.DataFrame(
        {
            "time": hours,
            "precipitation_mm": hourly_precip,
            "rain_mm": hourly_precip,
            "temperature_c": hourly_temp,
            "humidity_pct": hourly_hum,
        }
    )

    daily_rows = []
    for day_idx in range(5):
        day_dt = (now + timedelta(days=day_idx)).date()
        chunk = hourly_df.iloc[day_idx * 24 : (day_idx + 1) * 24]
        if chunk.empty:
            rain_sum = 38.0 + day_idx * 6.0
            tmax, tmin = 30.5, 24.5
        else:
            rain_sum = float(chunk["precipitation_mm"].sum())
            tmax = float(chunk["temperature_c"].max())
            tmin = float(chunk["temperature_c"].min())
        daily_rows.append(
            {
                "date": pd.to_datetime(day_dt),
                "precipitation_sum_mm": round(rain_sum, 1),
                "rain_sum_mm": round(rain_sum, 1),
                "temp_max_c": round(tmax, 1),
                "temp_min_c": round(tmin, 1),
                "precip_prob_max_pct": 75 if rain_sum > 35 else 45,
            }
        )

    daily_df = pd.DataFrame(daily_rows)

    return {
        "is_fallback": True,
        "source": "SAMPLE FALLBACK DATA (Open-Meteo Offline / Unreachable)",
        "error_note": f"{reason}. Showing clearly labelled offline sample forecast instead.",
        "location_label": f"{location_label} (Demo Fallback)",
        "latitude": float(latitude),
        "longitude": float(longitude),
        "elevation_m": None,
        "timezone": "Local (Simulated)",
        "current": {
            "temperature_c": hourly_temp[0],
            "humidity_pct": hourly_hum[0],
            "precipitation_mm": hourly_precip[0],
            "rain_mm": hourly_precip[0],
            "wind_speed_kmh": 18.4,
            "pressure_hpa": 1006.2,
            "observed_at": now.strftime("%Y-%m-%d %H:%M"),
        },
        "rain_next_24h_mm": round(sum(hourly_precip[:24]), 1),
        "rain_next_72h_mm": round(sum(hourly_precip[:72]), 1),
        "hourly_df": hourly_df,
        "daily_df": daily_df,
    }
