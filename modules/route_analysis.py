"""
Safe Route & Flood-Corridor Risk Analysis Module for FloodMind.

Design Principles:
1. NEVER claim that a route is guaranteed safe.
2. NEVER generate fake turn-by-turn street geometries when live routing data is unavailable.
3. Clearly explain routing limitations when offline or when OSRM cannot compute a path.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import folium
import pandas as pd
import requests

OSRM_ROUTE_URL = "https://router.project-osrm.org/route/v1/driving/{lon1},{lat1};{lon2},{lat2}"
OSRM_TIMEOUT_SEC = 5


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance between two coordinates in kilometers."""
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(min(1.0, math.sqrt(a)))


def _point_to_segment_distance_km(
    plat: float,
    plon: float,
    alat: float,
    alon: float,
    blat: float,
    blon: float,
) -> float:
    """Approximate minimum distance in km from point P to line segment A-B using equirectangular projection."""
    avg_lat_rad = math.radians((alat + blat + plat) / 3.0)
    kx = 111.32 * math.cos(avg_lat_rad)
    ky = 110.57

    ax, ay = alon * kx, alat * ky
    bx, by = blon * kx, blat * ky
    px, py = plon * kx, plat * ky

    dx, dy = bx - ax, by - ay
    seg_len_sq = dx * dx + dy * dy
    if seg_len_sq <= 1e-12:
        return math.hypot(px - ax, py - ay)

    t = max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / seg_len_sq))
    proj_x = ax + t * dx
    proj_y = ay + t * dy
    return math.hypot(px - proj_x, py - proj_y)


def _min_distance_to_polyline_km(
    plat: float,
    plon: float,
    coords_latlon: List[Tuple[float, float]],
) -> float:
    if len(coords_latlon) < 2:
        if not coords_latlon:
            return float("inf")
        return haversine_km(plat, plon, coords_latlon[0][0], coords_latlon[0][1])

    best = float("inf")
    # Subsample long polylines gently for fast interactive screening
    step = max(1, len(coords_latlon) // 150)
    sampled = coords_latlon[::step]
    if sampled[-1] != coords_latlon[-1]:
        sampled.append(coords_latlon[-1])

    for i in range(len(sampled) - 1):
        d = _point_to_segment_distance_km(
            plat, plon, sampled[i][0], sampled[i][1], sampled[i + 1][0], sampled[i + 1][1]
        )
        if d < best:
            best = d
    return best


def fetch_osrm_route(
    start_lat: float,
    start_lon: float,
    end_lat: float,
    end_lon: float,
) -> Dict[str, Any]:
    """
    Attempt to retrieve a road route geometry from the public OSRM service (no API key).
    Never synthesizes fake road paths on failure.
    """
    url = OSRM_ROUTE_URL.format(
        lon1=round(start_lon, 5),
        lat1=round(start_lat, 5),
        lon2=round(end_lon, 5),
        lat2=round(end_lat, 5),
    )
    try:
        resp = requests.get(
            url,
            params={"overview": "full", "geometries": "geojson"},
            timeout=OSRM_TIMEOUT_SEC,
        )
        resp.raise_for_status()
        payload = resp.json()
        routes = payload.get("routes") or []
        if payload.get("code") != "Ok" or not routes:
            return {
                "available": False,
                "geometry_latlon": [],
                "distance_km": None,
                "duration_min": None,
                "limitation_reason": (
                    "Public road-network routing (OSRM) could not compute a drivable path "
                    "between these coordinates (e.g., separated by sea/disconnected network)."
                ),
            }

        best = routes[0]
        raw_coords = best.get("geometry", {}).get("coordinates", [])
        latlon = [(float(c[1]), float(c[0])) for c in raw_coords if len(c) >= 2]
        if len(latlon) < 2:
            return {
                "available": False,
                "geometry_latlon": [],
                "distance_km": None,
                "duration_min": None,
                "limitation_reason": "Routing response contained insufficient road geometry.",
            }

        return {
            "available": True,
            "geometry_latlon": latlon,
            "distance_km": round(float(best.get("distance", 0.0)) / 1000.0, 1),
            "duration_min": round(float(best.get("duration", 0.0)) / 60.0, 0),
            "limitation_reason": None,
        }
    except requests.RequestException as exc:
        return {
            "available": False,
            "geometry_latlon": [],
            "distance_km": None,
            "duration_min": None,
            "limitation_reason": (
                f"Live road-network routing data is currently unavailable ({type(exc).__name__}). "
                "FloodMind does not invent fake street routes when routing feeds are unreachable."
            ),
        }
    except (ValueError, KeyError, TypeError) as exc:
        return {
            "available": False,
            "geometry_latlon": [],
            "distance_km": None,
            "duration_min": None,
            "limitation_reason": f"Routing data could not be parsed ({exc}).",
        }


def analyze_route_corridor(
    start_name: str,
    start_lat: float,
    start_lon: float,
    end_name: str,
    end_lat: float,
    end_lon: float,
    locations_df: pd.DataFrame,
    closures_df: pd.DataFrame,
    reports_df: pd.DataFrame,
    buffer_km: float = 25.0,
    try_live_routing: bool = True,
) -> Dict[str, Any]:
    """
    Evaluate flood-risk exposures, verified road closures, and community hazard reports
    along either a live OSRM road route (if available) or a straight-line reference corridor.
    """
    straight_km = round(haversine_km(start_lat, start_lon, end_lat, end_lon), 1)

    if try_live_routing:
        routing = fetch_osrm_route(start_lat, start_lon, end_lat, end_lon)
    else:
        routing = {
            "available": False,
            "geometry_latlon": [],
            "distance_km": None,
            "duration_min": None,
            "limitation_reason": (
                "Live road-network routing was disabled; performing straight-line corridor "
                "hazard proximity screening only (not a navigable turn-by-turn road route)."
            ),
        }

    reference_path = (
        routing["geometry_latlon"]
        if routing["available"]
        else [(start_lat, start_lon), (end_lat, end_lon)]
    )

    risk_hits: List[Dict[str, Any]] = []
    if locations_df is not None and not locations_df.empty:
        for _, row in locations_df.iterrows():
            lat = pd.to_numeric(row.get("latitude"), errors="coerce")
            lon = pd.to_numeric(row.get("longitude"), errors="coerce")
            if pd.isna(lat) or pd.isna(lon):
                continue
            dist_km = _min_distance_to_polyline_km(float(lat), float(lon), reference_path)
            if dist_km <= buffer_km:
                risk_hits.append(
                    {
                        "location_name": row.get("location_name"),
                        "risk_score": float(row.get("risk_score") or 0.0),
                        "risk_category": row.get("risk_category"),
                        "distance_from_corridor_km": round(dist_km, 1),
                        "latitude": float(lat),
                        "longitude": float(lon),
                        "is_demo": int(row.get("is_demo", 0)) == 1,
                    }
                )
    risk_hits.sort(key=lambda x: (-x["risk_score"], x["distance_from_corridor_km"]))

    closure_hits: List[Dict[str, Any]] = []
    if closures_df is not None and not closures_df.empty:
        for _, row in closures_df.iterrows():
            lat = pd.to_numeric(row.get("latitude"), errors="coerce")
            lon = pd.to_numeric(row.get("longitude"), errors="coerce")
            if pd.isna(lat) or pd.isna(lon):
                continue
            dist_km = _min_distance_to_polyline_km(float(lat), float(lon), reference_path)
            if dist_km <= buffer_km:
                closure_hits.append(
                    {
                        "road_name": row.get("road_name"),
                        "location_name": row.get("location_name"),
                        "status": row.get("status"),
                        "reason": row.get("reason"),
                        "distance_from_corridor_km": round(dist_km, 1),
                        "latitude": float(lat),
                        "longitude": float(lon),
                    }
                )

    report_hits: List[Dict[str, Any]] = []
    if reports_df is not None and not reports_df.empty:
        for _, row in reports_df.iterrows():
            lat = pd.to_numeric(row.get("latitude"), errors="coerce")
            lon = pd.to_numeric(row.get("longitude"), errors="coerce")
            if pd.isna(lat) or pd.isna(lon):
                continue
            dist_km = _min_distance_to_polyline_km(float(lat), float(lon), reference_path)
            if dist_km <= buffer_km:
                report_hits.append(
                    {
                        "location_name": row.get("location_name"),
                        "incident_type": row.get("incident_type"),
                        "severity": row.get("severity"),
                        "status": row.get("status"),
                        "distance_from_corridor_km": round(dist_km, 1),
                    }
                )

    high_or_crit = [h for h in risk_hits if h["risk_category"] in ("High", "Very High")]
    verified_closures = [c for c in closure_hits if "Closure" in str(c["status"])]

    if verified_closures or any(h["risk_category"] == "Very High" for h in high_or_crit):
        corridor_status = "High Hazard Exposure — Travel Discouraged Without Official Clearance"
        status_level = "Very High"
    elif high_or_crit or closure_hits:
        corridor_status = "Elevated Flood Advisory Along Corridor — Exercise Extreme Caution"
        status_level = "High"
    elif risk_hits:
        corridor_status = "Moderate Monitored Risk Nearby — Monitor Conditions (Not Guaranteed Safe)"
        status_level = "Moderate"
    else:
        corridor_status = "No Known Monitored High-Risk Hits in Buffer (Coverage Limited — Not Guaranteed Safe)"
        status_level = "Low"

    # Build corridor visualization map
    center_lat = (start_lat + end_lat) / 2.0
    center_lon = (start_lon + end_lon) / 2.0
    route_map = folium.Map(location=[center_lat, center_lon], zoom_start=6, tiles="OpenStreetMap")

    if routing["available"]:
        folium.PolyLine(
            routing["geometry_latlon"],
            color="#0D9488",
            weight=5,
            opacity=0.9,
            tooltip=f"OSRM Road Path ({routing['distance_km']} km)",
        ).add_to(route_map)
    else:
        folium.PolyLine(
            [(start_lat, start_lon), (end_lat, end_lon)],
            color="#64748B",
            weight=3,
            dash_array="8, 8",
            opacity=0.85,
            tooltip="Straight-line screening corridor (NOT a road route)",
        ).add_to(route_map)

    folium.Marker(
        [start_lat, start_lon],
        tooltip=f"Start: {start_name}",
        icon=folium.Icon(color="green", icon="play", prefix="glyphicon"),
    ).add_to(route_map)
    folium.Marker(
        [end_lat, end_lon],
        tooltip=f"Destination: {end_name}",
        icon=folium.Icon(color="darkblue", icon="flag", prefix="glyphicon"),
    ).add_to(route_map)

    for hit in risk_hits:
        color = "#DC2626" if hit["risk_category"] == "Very High" else (
            "#EA580C" if hit["risk_category"] == "High" else "#EAB308"
        )
        folium.CircleMarker(
            location=[hit["latitude"], hit["longitude"]],
            radius=9,
            color="#0B1E36",
            weight=1.5,
            fill=True,
            fill_color=color,
            fill_opacity=0.9,
            tooltip=f"{hit['location_name']} ({hit['risk_category']} - {hit['risk_score']:.1f})",
        ).add_to(route_map)

    for cl in closure_hits:
        folium.Marker(
            location=[cl["latitude"], cl["longitude"]],
            tooltip=f"Road Closure: {cl['road_name']} ({cl['status']})",
            icon=folium.Icon(color="red", icon="ban-circle", prefix="glyphicon"),
        ).add_to(route_map)

    route_map.fit_bounds([[min(start_lat, end_lat), min(start_lon, end_lon)], [max(start_lat, end_lat), max(start_lon, end_lon)]])

    return {
        "routing_available": routing["available"],
        "limitation_reason": routing["limitation_reason"],
        "road_distance_km": routing["distance_km"],
        "duration_min": routing["duration_min"],
        "straight_line_km": straight_km,
        "corridor_status": corridor_status,
        "status_level": status_level,
        "risk_hits": risk_hits,
        "closure_hits": closure_hits,
        "report_hits": report_hits,
        "route_map": route_map,
        "safety_disclaimer": (
            "SAFETY NOTICE: FloodMind never guarantees that any route is safe. "
            "Monitored sensor coverage is sparse, flash flooding can submerge roads within minutes, "
            "and community reports may be unverified. Always obey local emergency and traffic authorities."
        ),
    }
