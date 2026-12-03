"""
Interactive Folium Flood Risk Map Module for FloodMind.

Handles empty datasets, invalid/missing coordinates, demo data labelling,
and optional overlays for road closures, community reports, and risk heatmaps.
"""

from __future__ import annotations

from typing import Optional, Tuple

import folium
from folium.plugins import HeatMap
import pandas as pd

COLOR_MAP = {
    "Low": "#16A34A",
    "Moderate": "#EAB308",
    "High": "#EA580C",
    "Very High": "#DC2626",
}

RADIUS_MAP = {
    "Low": 7,
    "Moderate": 9,
    "High": 11,
    "Very High": 14,
}


def _clean_coords(df: pd.DataFrame) -> pd.DataFrame:
    """Filter rows with valid numeric latitude/longitude coordinates."""
    if df is None or df.empty:
        return pd.DataFrame()
    if "latitude" not in df.columns or "longitude" not in df.columns:
        return pd.DataFrame()

    cleaned = df.copy()
    cleaned["latitude"] = pd.to_numeric(cleaned["latitude"], errors="coerce")
    cleaned["longitude"] = pd.to_numeric(cleaned["longitude"], errors="coerce")
    cleaned = cleaned.dropna(subset=["latitude", "longitude"])
    cleaned = cleaned[
        (cleaned["latitude"].between(-90.0, 90.0))
        & (cleaned["longitude"].between(-180.0, 180.0))
    ]
    return cleaned


def build_flood_risk_map(
    locations_df: pd.DataFrame,
    closures_df: Optional[pd.DataFrame] = None,
    reports_df: Optional[pd.DataFrame] = None,
    show_heatmap: bool = False,
    show_closures: bool = True,
    show_reports: bool = True,
    show_risk_zones: bool = True,
    center: Optional[Tuple[float, float]] = None,
    zoom_start: int = 4,
) -> Tuple[Optional[folium.Map], int]:
    """
    Construct a Folium map with risk-coded location markers, risk zones, and overlays.
    Returns (folium.Map | None, valid_marker_count).
    """
    clean_locs = _clean_coords(locations_df)
    if clean_locs.empty and center is None:
        return None, 0

    if center is not None:
        map_center = [float(center[0]), float(center[1])]
    else:
        map_center = [
            float(clean_locs["latitude"].mean()),
            float(clean_locs["longitude"].mean()),
        ]

    fmap = folium.Map(
        location=map_center,
        zoom_start=zoom_start,
        tiles="OpenStreetMap",
        control_scale=True,
    )

    # Add risk zone circles and location markers
    if not clean_locs.empty:
        locs_group = folium.FeatureGroup(name="Monitored & Analyzed Locations", show=True)
        for _, row in clean_locs.iterrows():
            lat = float(row["latitude"])
            lon = float(row["longitude"])
            name = str(row.get("location_name", "Unknown"))
            region = str(row.get("region", ""))
            score = float(row.get("risk_score") or 0.0)
            cat = str(row.get("risk_category", "Moderate"))
            color = COLOR_MAP.get(cat, "#0D9488")
            radius = RADIUS_MAP.get(cat, 9)
            is_demo = int(row.get("is_demo", 0)) == 1 or str(row.get("data_source", "")).startswith("DEMO")
            source_badge = "DEMO DATA" if is_demo else "USER ANALYSIS"
            rain24 = row.get("rainfall_24h_mm", "N/A")
            elev = row.get("elevation_m", "N/A")
            river = row.get("river_distance_km", "N/A")

            popup_html = f"""
            <div style="font-family: Arial, sans-serif; min-width: 220px;">
                <div style="font-size: 11px; font-weight: bold; color: #0F2942; background: #E2E8F0;
                            padding: 2px 6px; border-radius: 4px; display: inline-block; margin-bottom: 4px;">
                    {source_badge}
                </div>
                <h4 style="margin: 2px 0 4px 0; color: #0B1E36;">{name}</h4>
                <div style="font-size: 12px; color: #475569; margin-bottom: 6px;">{region}</div>
                <div style="font-size: 13px; margin-bottom: 4px;">
                    <strong>Risk Score:</strong> {score:.1f}/100
                    <span style="color: {color}; font-weight: bold;">({cat})</span>
                </div>
                <div style="font-size: 12px; color: #334155;">
                    24h Rainfall: <b>{rain24} mm</b><br>
                    Elevation: <b>{elev} m</b> | River Dist: <b>{river} km</b>
                </div>
            </div>
            """

            if show_risk_zones:
                zone_meters = 4500 + int(score * 160)
                folium.Circle(
                    location=[lat, lon],
                    radius=zone_meters,
                    color=color,
                    weight=1.5,
                    fill=True,
                    fill_color=color,
                    fill_opacity=0.16,
                ).add_to(locs_group)

            folium.CircleMarker(
                location=[lat, lon],
                radius=radius,
                color="#0B1E36",
                weight=1.5,
                fill=True,
                fill_color=color,
                fill_opacity=0.92,
                tooltip=f"{name} | {cat} ({score:.1f}/100) [{source_badge}]",
                popup=folium.Popup(popup_html, max_width=280),
            ).add_to(locs_group)

        locs_group.add_to(fmap)

        if show_heatmap:
            heat_points = [
                [
                    float(r["latitude"]),
                    float(r["longitude"]),
                    max(0.1, min(1.0, float(r.get("risk_score") or 0.0) / 100.0)),
                ]
                for _, r in clean_locs.iterrows()
            ]
            if heat_points:
                HeatMap(heat_points, name="Flood Risk Intensity Heatmap", radius=24, blur=18).add_to(fmap)

    # Verified road closures overlay
    if show_closures and closures_df is not None and not closures_df.empty:
        clean_closures = _clean_coords(closures_df)
        if not clean_closures.empty:
            closure_group = folium.FeatureGroup(name="Road Closures & Advisories", show=True)
            for _, row in clean_closures.iterrows():
                status = str(row.get("status", "Advisory"))
                icon_color = "darkred" if "Closure" in status else "cadetblue"
                folium.Marker(
                    location=[float(row["latitude"]), float(row["longitude"])],
                    tooltip=f"Road: {row.get('road_name')} ({status})",
                    popup=folium.Popup(
                        f"<b>{row.get('road_name')}</b><br>"
                        f"Status: {status}<br>"
                        f"Location: {row.get('location_name')}<br>"
                        f"Reason: {row.get('reason')}<br>"
                        f"Source: {row.get('source')}",
                        max_width=260,
                    ),
                    icon=folium.Icon(color=icon_color, icon="exclamation-sign", prefix="glyphicon"),
                ).add_to(closure_group)
            closure_group.add_to(fmap)

    # Community reports overlay
    if show_reports and reports_df is not None and not reports_df.empty:
        clean_reports = _clean_coords(reports_df)
        if not clean_reports.empty:
            rep_group = folium.FeatureGroup(name="Community Reports", show=True)
            for _, row in clean_reports.iterrows():
                status = str(row.get("status", "Pending (Unverified)"))
                is_verified = status == "Verified"
                marker_color = "blue" if is_verified else "lightgray"
                folium.Marker(
                    location=[float(row["latitude"]), float(row["longitude"])],
                    tooltip=f"Report ({status}): {row.get('incident_type')} at {row.get('location_name')}",
                    popup=folium.Popup(
                        f"<b>{row.get('incident_type')}</b><br>"
                        f"Verification: <b>{status}</b><br>"
                        f"Severity: {row.get('severity')}<br>"
                        f"Details: {row.get('description')}",
                        max_width=260,
                    ),
                    icon=folium.Icon(color=marker_color, icon="info-sign", prefix="glyphicon"),
                ).add_to(rep_group)
            rep_group.add_to(fmap)

    folium.LayerControl(collapsed=True).add_to(fmap)

    # Add fixed legend overlay
    legend_html = """
    <div style="
        position: fixed; bottom: 24px; left: 24px; z-index: 9999;
        background-color: rgba(255, 255, 255, 0.95);
        border: 1px solid #CBD5E1; border-radius: 8px;
        padding: 10px 12px; font-family: Arial, sans-serif; font-size: 12px;
        box-shadow: 0 2px 8px rgba(15, 41, 66, 0.18);">
        <div style="font-weight: 700; color: #0B1E36; margin-bottom: 6px;">
            FloodMind Risk Legend <span style="background:#E2E8F0;padding:1px 5px;border-radius:3px;font-size:10px;">INCLUDES DEMO DATA</span>
        </div>
        <div><span style="color:#DC2626;">&#9679;</span> Very High (75–100)</div>
        <div><span style="color:#EA580C;">&#9679;</span> High (50–74.9)</div>
        <div><span style="color:#EAB308;">&#9679;</span> Moderate (25–49.9)</div>
        <div><span style="color:#16A34A;">&#9679;</span> Low (0–24.9)</div>
    </div>
    """
    fmap.get_root().html.add_child(folium.Element(legend_html))

    return fmap, len(clean_locs)
