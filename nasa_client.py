"""
nasa_client.py
--------------
Simple HTTP client for two free NASA Open APIs:
1. DONKI Solar Flare API (FLR): recent solar flare events.
2. NeoWs Feed API: Near-Earth Asteroids grouped by close-approach date.

This file keeps all raw API logic in one place so the rest of the project
(tools, LangGraph agent, and Streamlit dashboard) can work with clean Python dicts.
"""

from __future__ import annotations

import os
from datetime import date, datetime, timedelta
from typing import Any

import requests
from dotenv import load_dotenv

# Load variables from .env into os.environ (if a .env file exists).
load_dotenv()

# Official NASA API endpoints.
# DONKI solar flares moved to CCMC's public endpoint and require NO API key.
DONKI_FLR_URL = "https://ccmc.gsfc.nasa.gov/DONKI/WS/get/FLR"
# NeoWs asteroids remain on api.nasa.gov and use NASA_API_KEY (or DEMO_KEY).
NEOWS_FEED_URL = "https://api.nasa.gov/neo/rest/v1/feed"

# Wait up to 20 seconds for NASA to respond before giving up.
REQUEST_TIMEOUT_SECONDS = 20

# NASA NeoWs allows a maximum of 7 days (inclusive) per single API request.
NEOWS_MAX_DAYS_PER_REQUEST = 7

# Solar flare classes roughly scale in powers of 10 of peak X-ray flux (W/m^2).
# Having this lookup helps us sort flares and plot them nicely on a chart.
FLARE_CLASS_FLUX_SCALE: dict[str, float] = {
    "A": 1e-8,
    "B": 1e-7,
    "C": 1e-6,
    "M": 1e-5,
    "X": 1e-4,
}


class NasaApiError(Exception):
    """Custom exception raised when a NASA API request fails."""


def get_nasa_api_key() -> str:
    """Return the NASA API key from .env, falling back to DEMO_KEY."""
    key = os.getenv("NASA_API_KEY", "").strip()
    return key if key else "DEMO_KEY"


def _to_date(value: str | date) -> date:
    """Convert a 'YYYY-MM-DD' string or date object into a Python date."""
    if isinstance(value, date):
        return value
    try:
        return datetime.strptime(value.strip(), "%Y-%m-%d").date()
    except ValueError as exc:
        raise ValueError(
            f"Invalid date '{value}'. Please use YYYY-MM-DD format."
        ) from exc


def _make_request(url: str, params: dict[str, str]) -> Any:
    """Send a GET request to NASA and turn common failures into friendly errors."""
    try:
        response = requests.get(url, params=params, timeout=REQUEST_TIMEOUT_SECONDS)
    except requests.exceptions.Timeout as exc:
        raise NasaApiError(
            "NASA's API timed out. Please try again in a moment."
        ) from exc
    except requests.exceptions.ConnectionError as exc:
        raise NasaApiError(
            "Could not connect to NASA's API. Check your internet connection."
        ) from exc
    except requests.exceptions.RequestException as exc:
        raise NasaApiError(f"Network error while contacting NASA: {exc}") from exc

    # Handle the most common NASA HTTP error codes clearly for beginners.
    if response.status_code == 429:
        raise NasaApiError(
            "NASA API rate limit reached (HTTP 429). If you are using DEMO_KEY, "
            "add a free personal key from https://api.nasa.gov/ to your .env file."
        )
    if response.status_code == 403:
        raise NasaApiError(
            "NASA API rejected the API key (HTTP 403). Double-check NASA_API_KEY in .env."
        )
    if response.status_code >= 400:
        raise NasaApiError(
            f"NASA API returned HTTP {response.status_code}: {response.text[:200]}"
        )

    # DONKI sometimes returns an empty body when there are no flares in the window.
    if not response.text.strip():
        return []

    try:
        return response.json()
    except ValueError as exc:
        raise NasaApiError("NASA returned invalid JSON data.") from exc


def parse_flare_class(class_type: str | None) -> tuple[str, float, float]:
    """
    Parse a solar flare class string like 'M4.5' or 'X1.2'.

    Returns:
        (class_letter, magnitude_number, approx_peak_flux_wm2)
    """
    if not class_type:
        return ("Unknown", 0.0, 0.0)

    cleaned = class_type.strip().upper()
    letter = cleaned[0]
    if letter not in FLARE_CLASS_FLUX_SCALE:
        return ("Unknown", 0.0, 0.0)

    try:
        magnitude = float(cleaned[1:])
    except ValueError:
        magnitude = 0.0

    approx_flux = FLARE_CLASS_FLUX_SCALE[letter] * magnitude
    return (letter, magnitude, approx_flux)


def get_solar_flares(start_date: str | date, end_date: str | date) -> list[dict[str, Any]]:
    """
    Fetch solar flares from NASA DONKI (FLR) between start_date and end_date.

    Uses the public CCMC DONKI endpoint (no API key required).
    Returns a list of cleaned dictionaries sorted newest peak_time first.
    """
    start = _to_date(start_date)
    end = _to_date(end_date)
    if start > end:
        raise ValueError("start_date must be on or before end_date.")

    params = {
        "startDate": start.isoformat(),
        "endDate": end.isoformat(),
    }

    raw_data = _make_request(DONKI_FLR_URL, params)
    if not isinstance(raw_data, list):
        return []

    flares: list[dict[str, Any]] = []
    for item in raw_data:
        class_type = item.get("classType") or "Unknown"
        class_letter, magnitude, approx_flux = parse_flare_class(class_type)

        flares.append(
            {
                "flare_id": item.get("flrID", ""),
                "class_type": class_type,
                "class_letter": class_letter,
                "magnitude": magnitude,
                "approx_flux_wm2": approx_flux,
                "begin_time": item.get("beginTime", ""),
                "peak_time": item.get("peakTime") or item.get("beginTime", ""),
                "end_time": item.get("endTime", ""),
                "source_location": item.get("sourceLocation") or "Unknown",
                "active_region": item.get("activeRegionNum"),
                "link": item.get("link", ""),
            }
        )

    # Sort newest flares first so the most recent activity appears at the top.
    flares.sort(key=lambda f: f["peak_time"], reverse=True)
    return flares


def _fetch_neows_chunk(start: date, end: date, api_key: str) -> list[dict[str, Any]]:
    """Fetch a single NeoWs window (must be 7 days or shorter)."""
    params = {
        "start_date": start.isoformat(),
        "end_date": end.isoformat(),
        "api_key": api_key,
    }
    raw_data = _make_request(NEOWS_FEED_URL, params)
    if not isinstance(raw_data, dict):
        return []

    near_earth_objects = raw_data.get("near_earth_objects", {})
    asteroids: list[dict[str, Any]] = []

    for approach_date, objects in near_earth_objects.items():
        for obj in objects:
            # Close-approach data is a list; take the first entry for this date.
            approaches = obj.get("close_approach_data", [])
            if not approaches:
                continue
            approach = approaches[0]

            diameter_m = obj.get("estimated_diameter", {}).get("meters", {})
            min_diam = float(diameter_m.get("estimated_diameter_min", 0.0))
            max_diam = float(diameter_m.get("estimated_diameter_max", 0.0))
            avg_diam = (min_diam + max_diam) / 2.0

            miss_distance = approach.get("miss_distance", {})
            velocity = approach.get("relative_velocity", {})

            miss_km = float(miss_distance.get("kilometers", 0.0))
            miss_lunar = float(miss_distance.get("lunar", 0.0))
            velocity_kmh = float(velocity.get("kilometers_per_hour", 0.0))

            asteroids.append(
                {
                    "id": obj.get("id", ""),
                    "name": obj.get("name", "Unknown"),
                    "close_approach_date": approach.get(
                        "close_approach_date", approach_date
                    ),
                    "close_approach_time": approach.get("close_approach_date_full", ""),
                    "miss_distance_km": round(miss_km, 2),
                    "miss_distance_lunar": round(miss_lunar, 2),
                    "velocity_kmh": round(velocity_kmh, 2),
                    "diameter_min_m": round(min_diam, 2),
                    "diameter_max_m": round(max_diam, 2),
                    "diameter_avg_m": round(avg_diam, 2),
                    "is_potentially_hazardous": bool(
                        obj.get("is_potentially_hazardous_asteroid", False)
                    ),
                    "jpl_url": obj.get("nasa_jpl_url", ""),
                }
            )

    return asteroids


def get_asteroids(start_date: str | date, end_date: str | date) -> list[dict[str, Any]]:
    """
    Fetch Near-Earth Asteroids from NASA NeoWs between start_date and end_date.

    Because NeoWs only allows 7 days per call, longer ranges are automatically
    split into smaller 7-day chunks and combined.

    Returns a list of cleaned dictionaries sorted by closest miss distance first.
    """
    start = _to_date(start_date)
    end = _to_date(end_date)
    if start > end:
        raise ValueError("start_date must be on or before end_date.")

    api_key = get_nasa_api_key()
    all_asteroids: list[dict[str, Any]] = []
    seen_keys: set[tuple[str, str]] = set()

    current = start
    while current <= end:
        # Example: if current is Jan 1, current + 6 days = Jan 7 (7 days inclusive).
        chunk_end = min(
            current + timedelta(days=NEOWS_MAX_DAYS_PER_REQUEST - 1),
            end,
        )
        chunk_items = _fetch_neows_chunk(current, chunk_end, api_key)

        for item in chunk_items:
            unique_key = (item["id"], item["close_approach_date"])
            if unique_key not in seen_keys:
                seen_keys.add(unique_key)
                all_asteroids.append(item)

        current = chunk_end + timedelta(days=1)

    # Sort closest approaches first so the most relevant objects appear first.
    all_asteroids.sort(key=lambda a: a["miss_distance_km"])
    return all_asteroids
