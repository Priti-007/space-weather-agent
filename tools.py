"""
tools.py
--------
LangChain tool wrappers around nasa_client.py.

Each function decorated with @tool can be discovered and called automatically
by our Gemini-powered LangGraph agent. Clear docstrings and type hints tell
the LLM *when* to call each tool and *what* arguments to pass.
"""

from __future__ import annotations

from collections import Counter
from datetime import date, timedelta
from typing import Any

from langchain_core.tools import tool

from nasa_client import NasaApiError, get_asteroids, get_solar_flares

# Helpful orbital distance benchmarks for explaining asteroid risk to beginners.
GEO_ORBIT_KM = 35_786  # Typical geostationary weather/comms satellite altitude.
LUNAR_DISTANCE_KM = 384_400  # Average Earth-to-Moon distance.


def _assess_flare_risk(class_counts: Counter[str]) -> tuple[str, str]:
    """Return a simple satellite-risk rating based on solar flare classes."""
    x_count = class_counts.get("X", 0)
    m_count = class_counts.get("M", 0)

    if x_count > 0:
        return (
            "High",
            f"{x_count} X-class flare(s) detected. X-class flares are the strongest "
            "category and can cause widespread radio blackouts, GPS errors, and "
            "increased radiation risk for satellites and astronauts.",
        )
    if m_count >= 3:
        return (
            "Elevated",
            f"{m_count} M-class flares detected. Multiple M-class flares can cause "
            "brief high-frequency radio blackouts and minor satellite/navigation disruptions.",
        )
    if m_count > 0:
        return (
            "Moderate",
            f"{m_count} M-class flare(s) detected. Possible brief polar radio blackouts "
            "and minor space weather effects on satellites.",
        )
    return (
        "Low",
        "Only minor (C/B/A-class) or no solar flares detected in this window. "
        "Minimal direct flare risk to satellites.",
    )


def _summarize_flares(
    flares: list[dict[str, Any]], start_date: str, end_date: str
) -> dict[str, Any]:
    """Build a concise, LLM-friendly summary dictionary for solar flares."""
    class_counts = Counter(f["class_letter"] for f in flares)
    strongest = (
        max(flares, key=lambda f: f["approx_flux_wm2"]) if flares else None
    )
    risk_level, risk_note = _assess_flare_risk(class_counts)

    # Limit the detailed list so tool responses stay concise and fast for Gemini.
    top_flares = sorted(
        flares, key=lambda f: f["approx_flux_wm2"], reverse=True
    )[:15]

    return {
        "start_date": start_date,
        "end_date": end_date,
        "total_flares": len(flares),
        "counts_by_class": {
            "X": class_counts.get("X", 0),
            "M": class_counts.get("M", 0),
            "C": class_counts.get("C", 0),
            "B": class_counts.get("B", 0),
            "A": class_counts.get("A", 0),
        },
        "strongest_flare": strongest,
        "satellite_risk_level": risk_level,
        "satellite_risk_note": risk_note,
        "notable_flares": top_flares,
    }


def _summarize_asteroids(
    asteroids: list[dict[str, Any]], start_date: str, end_date: str
) -> dict[str, Any]:
    """Build a concise, LLM-friendly summary dictionary for Near-Earth Asteroids."""
    hazardous = [a for a in asteroids if a["is_potentially_hazardous"]]
    closer_than_moon = [
        a for a in asteroids if a["miss_distance_km"] < LUNAR_DISTANCE_KM
    ]
    closer_than_geo = [
        a for a in asteroids if a["miss_distance_km"] < GEO_ORBIT_KM
    ]
    closest = asteroids[0] if asteroids else None
    largest = (
        max(asteroids, key=lambda a: a["diameter_avg_m"]) if asteroids else None
    )

    if closer_than_geo:
        risk_level = "High"
        risk_note = (
            f"{len(closer_than_geo)} asteroid(s) pass closer than geostationary "
            f"satellite orbit (~{GEO_ORBIT_KM:,} km)!"
        )
    elif closer_than_moon:
        risk_level = "Moderate"
        risk_note = (
            f"{len(closer_than_moon)} asteroid(s) pass closer than the Moon "
            f"(~{LUNAR_DISTANCE_KM:,} km), but outside geostationary satellite orbit "
            f"(~{GEO_ORBIT_KM:,} km)."
        )
    else:
        risk_level = "Low"
        risk_note = (
            "All tracked asteroids stay well beyond the Moon's orbit "
            f"(~{LUNAR_DISTANCE_KM:,} km) and far from satellites "
            f"(GEO orbit is ~{GEO_ORBIT_KM:,} km). Even 'potentially hazardous' "
            "asteroids (PHAs) are tagged by long-term orbit criteria, not immediate impact."
        )

    return {
        "start_date": start_date,
        "end_date": end_date,
        "total_asteroids": len(asteroids),
        "potentially_hazardous_count": len(hazardous),
        "closer_than_moon_count": len(closer_than_moon),
        "closer_than_geo_orbit_count": len(closer_than_geo),
        "closest_asteroid": closest,
        "largest_asteroid": largest,
        "satellite_risk_level": risk_level,
        "satellite_risk_note": risk_note,
        "closest_10_asteroids": asteroids[:10],
        "potentially_hazardous_asteroids": hazardous[:10],
    }


@tool
def fetch_solar_flares(start_date: str, end_date: str) -> dict[str, Any]:
    """
    Fetch solar flare events from NASA DONKI (FLR) for a date range.

    Use this tool when the user asks about solar flares, solar activity,
    X-class or M-class flares, radio blackouts, or radiation risks to satellites.

    Args:
        start_date: Start date in YYYY-MM-DD format.
        end_date: End date in YYYY-MM-DD format.
    """
    try:
        flares = get_solar_flares(start_date, end_date)
        return _summarize_flares(flares, start_date, end_date)
    except (NasaApiError, ValueError) as exc:
        return {"error": str(exc)}


@tool
def fetch_near_earth_asteroids(start_date: str, end_date: str) -> dict[str, Any]:
    """
    Fetch Near-Earth Asteroids (NEOs) from NASA NeoWs for a date range.

    Use this tool when the user asks about asteroids, close approaches,
    miss distances, or potentially hazardous asteroids (PHAs).

    Args:
        start_date: Start date in YYYY-MM-DD format.
        end_date: End date in YYYY-MM-DD format.
    """
    try:
        asteroids = get_asteroids(start_date, end_date)
        return _summarize_asteroids(asteroids, start_date, end_date)
    except (NasaApiError, ValueError) as exc:
        return {"error": str(exc)}


@tool
def get_space_safety_overview(days: int = 7) -> dict[str, Any]:
    """
    Get a combined space-weather and asteroid safety overview for satellites.

    Fetches:
    - Recent solar flares from NASA DONKI over the past `days` days (ending today).
    - Upcoming Near-Earth Asteroids from NASA NeoWs over the next `days` days (starting today).

    Use this tool for broad questions like "Is anything dangerous for satellites this week?"
    or "Give me a space safety briefing."

    Args:
        days: Number of days to inspect (clamped between 1 and 14; default is 7).
    """
    safe_days = max(1, min(int(days), 14))
    today = date.today()

    flare_start = (today - timedelta(days=safe_days - 1)).isoformat()
    flare_end = today.isoformat()
    asteroid_start = today.isoformat()
    asteroid_end = (today + timedelta(days=safe_days - 1)).isoformat()

    result: dict[str, Any] = {
        "as_of_date": today.isoformat(),
        "window_days": safe_days,
    }

    # Fetch each source independently so one API error doesn't hide the other data.
    try:
        flares = get_solar_flares(flare_start, flare_end)
        result["solar_flares"] = _summarize_flares(flares, flare_start, flare_end)
    except (NasaApiError, ValueError) as exc:
        result["solar_flares"] = {"error": str(exc)}

    try:
        asteroids = get_asteroids(asteroid_start, asteroid_end)
        result["asteroids"] = _summarize_asteroids(
            asteroids, asteroid_start, asteroid_end
        )
    except (NasaApiError, ValueError) as exc:
        result["asteroids"] = {"error": str(exc)}

    return result


# Export the list of tools so agent.py can bind them to Gemini cleanly.
NASA_TOOLS = [
    fetch_solar_flares,
    fetch_near_earth_asteroids,
    get_space_safety_overview,
]
