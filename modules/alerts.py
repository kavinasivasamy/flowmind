"""
Early Warning System & Threshold Alert Engine for FloodMind.

Generates in-app alerts from analyzed flood-risk scores and threshold rules.
Does NOT claim SMS, email, or external push notifications were sent.
"""

from __future__ import annotations

from typing import Any, Dict, List

import pandas as pd

from modules.database import create_alert, get_alerts_df, get_locations_df


ACTION_BY_LEVEL = {
    "Very High": (
        "Issue immediate local flood warning; avoid floodplains, basements, and submerged roads; "
        "prepare evacuation routes per municipal authority guidance."
    ),
    "High": (
        "Activate flood watch; clear critical storm drains, stage emergency supplies, "
        "and restrict non-essential travel through low-lying corridors."
    ),
    "Moderate": (
        "Monitor 24h rainfall forecasts and inspect local drainage bottlenecks."
    ),
    "Low": (
        "Routine monitoring only."
    ),
}

TYPE_BY_LEVEL = {
    "Very High": "Critical Flood Warning",
    "High": "High Flood Watch",
    "Moderate": "Moderate Rainfall Advisory",
    "Low": "Normal Status",
}


def evaluate_risk_thresholds(
    high_threshold: float = 50.0,
    critical_threshold: float = 75.0,
) -> Dict[str, Any]:
    """
    Scan all locations in the database and generate active alerts for any location
    exceeding thresholds without an existing active alert at that risk level.
    """
    locations_df = get_locations_df()
    existing_df = get_alerts_df()

    if locations_df.empty:
        return {"created_count": 0, "checked_count": 0, "new_alerts": []}

    active_pairs = set()
    if not existing_df.empty:
        active_rows = existing_df[existing_df["status"] == "Active"]
        for _, row in active_rows.iterrows():
            active_pairs.add((str(row["location_name"]), str(row["risk_level"])))

    new_alerts: List[Dict[str, Any]] = []
    for _, loc in locations_df.iterrows():
        score = float(loc.get("risk_score") or 0.0)
        loc_name = str(loc.get("location_name", "Unknown"))
        is_demo = int(loc.get("is_demo", 0))

        if score >= critical_threshold:
            level = "Very High"
        elif score >= high_threshold:
            level = "High"
        else:
            continue

        if (loc_name, level) in active_pairs:
            continue

        reason = (
            f"Risk score {score:.1f}/100 crossed {level} threshold "
            f"(24h rain: {loc.get('rainfall_24h_mm', 'N/A')} mm, "
            f"river distance: {loc.get('river_distance_km', 'N/A')} km)."
        )
        action = ACTION_BY_LEVEL[level]
        alert_type = TYPE_BY_LEVEL[level]
        if is_demo:
            alert_type = f"{alert_type} (Demo)"

        create_alert(
            alert_type=alert_type,
            location_name=loc_name,
            risk_level=level,
            risk_score=score,
            reason=reason,
            recommended_action=action,
            is_demo=is_demo,
        )
        active_pairs.add((loc_name, level))
        new_alerts.append(
            {
                "location_name": loc_name,
                "risk_level": level,
                "risk_score": score,
                "alert_type": alert_type,
            }
        )

    return {
        "created_count": len(new_alerts),
        "checked_count": len(locations_df),
        "new_alerts": new_alerts,
    }
