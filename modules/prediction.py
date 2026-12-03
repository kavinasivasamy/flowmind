"""
Local Flood Risk Prediction & Transparent Weighted-Risk Estimation Engine.

No external LLM or paid AI API key is required.
Explicitly distinguishes heuristic weighted-risk estimates from experimental
demo scikit-learn fits on sample data (neither is claimed as a validated
hydrological ML model without ground-truth calibration).
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

RISK_CATEGORIES = [
    {
        "min": 0.0,
        "max": 25.0,
        "label": "Low",
        "color": "#16A34A",
        "bg": "#DCFCE7",
        "folium_color": "green",
        "rank": 1,
        "guidance": "Normal monitoring. Maintain routine drainage checks and stay informed of forecast updates.",
    },
    {
        "min": 25.0,
        "max": 50.0,
        "label": "Moderate",
        "color": "#CA8A04",
        "bg": "#FEF9C3",
        "folium_color": "beige",
        "rank": 2,
        "guidance": "Elevated caution. Inspect local storm drains, monitor rainfall advisories, and avoid low-lying underpasses during heavy showers.",
    },
    {
        "min": 50.0,
        "max": 75.0,
        "label": "High",
        "color": "#EA580C",
        "bg": "#FFEDD5",
        "folium_color": "orange",
        "rank": 3,
        "guidance": "Flood watch conditions. Prepare emergency kits, move valuables above ground level, and check local official advisories before travel.",
    },
    {
        "min": 75.0,
        "max": 101.0,
        "label": "Very High",
        "color": "#DC2626",
        "bg": "#FEE2E2",
        "folium_color": "red",
        "rank": 4,
        "guidance": "Critical flood-risk conditions. Avoid floodplains and submerged roads, follow local authority evacuation directives, and monitor official alerts.",
    },
]

DEFAULT_INPUTS = {
    "rainfall_24h_mm": 50.0,
    "rainfall_72h_mm": 110.0,
    "elevation_m": 45.0,
    "slope_deg": 2.0,
    "river_distance_km": 2.5,
    "drainage_score": 50.0,
    "soil_moisture_pct": 55.0,
    "historical_floods_5yr": 2,
}

FEATURE_COLUMNS = [
    "rainfall_24h_mm",
    "rainfall_72h_mm",
    "elevation_m",
    "slope_deg",
    "river_distance_km",
    "drainage_score",
    "soil_moisture_pct",
    "historical_floods_5yr",
]


def _is_valid_number(value: Any) -> bool:
    if value is None:
        return False
    try:
        num = float(value)
        return not (math.isnan(num) or math.isinf(num))
    except (TypeError, ValueError):
        return False


def categorize_risk(score: float) -> Dict[str, Any]:
    """Map a 0-100 flood risk score to its risk category metadata."""
    clamped = max(0.0, min(100.0, float(score)))
    for cat in RISK_CATEGORIES:
        if cat["min"] <= clamped < cat["max"]:
            return dict(cat)
    return dict(RISK_CATEGORIES[-1])


def calculate_flood_risk(
    rainfall_24h_mm: Optional[float] = None,
    rainfall_72h_mm: Optional[float] = None,
    elevation_m: Optional[float] = None,
    slope_deg: Optional[float] = None,
    river_distance_km: Optional[float] = None,
    drainage_score: Optional[float] = None,
    soil_moisture_pct: Optional[float] = None,
    historical_floods_5yr: Optional[float] = None,
) -> Dict[str, Any]:
    """
    Calculate a transparent 0-100 flood-risk score using weighted hydro-topographic factors.

    Returns detailed factor breakdowns, data availability metrics, and plain-English reasons.
    """
    raw_inputs = {
        "rainfall_24h_mm": rainfall_24h_mm,
        "rainfall_72h_mm": rainfall_72h_mm,
        "elevation_m": elevation_m,
        "slope_deg": slope_deg,
        "river_distance_km": river_distance_km,
        "drainage_score": drainage_score,
        "soil_moisture_pct": soil_moisture_pct,
        "historical_floods_5yr": historical_floods_5yr,
    }

    missing_fields: List[str] = []
    resolved: Dict[str, float] = {}
    for key, val in raw_inputs.items():
        if _is_valid_number(val):
            resolved[key] = float(val)
        else:
            missing_fields.append(key)
            resolved[key] = float(DEFAULT_INPUTS[key])

    # Clamp inputs to physically meaningful bounds
    r24 = max(0.0, resolved["rainfall_24h_mm"])
    r72 = max(r24, max(0.0, resolved["rainfall_72h_mm"]))
    elev = max(-5.0, resolved["elevation_m"])
    slope = max(0.0, min(90.0, resolved["slope_deg"]))
    river_dist = max(0.0, resolved["river_distance_km"])
    drainage = max(0.0, min(100.0, resolved["drainage_score"]))
    soil = max(0.0, min(100.0, resolved["soil_moisture_pct"]))
    hist = max(0.0, resolved["historical_floods_5yr"])

    # 1. Rainfall factor (weight 0.32)
    r24_sub = min(100.0, (r24 / 200.0) * 100.0)
    r72_sub = min(100.0, (r72 / 400.0) * 100.0)
    rain_risk = 0.60 * r24_sub + 0.40 * r72_sub

    # 2. Elevation & terrain slope factor (weight 0.20)
    elev_risk = max(0.0, min(100.0, 100.0 * math.exp(-max(0.0, elev) / 45.0)))
    slope_risk = max(0.0, min(100.0, 100.0 * math.exp(-slope / 3.5)))
    topo_risk = 0.65 * elev_risk + 0.35 * slope_risk

    # 3. River proximity factor (weight 0.18)
    river_risk = max(0.0, min(100.0, 100.0 * math.exp(-river_dist / 2.2)))

    # 4. Drainage capacity deficit (weight 0.16)
    drainage_risk = 100.0 - drainage

    # 5. Antecedent soil moisture & flood history (weight 0.14)
    hist_risk = min(100.0, (hist / 6.0) * 100.0)
    antecedent_risk = 0.45 * soil + 0.55 * hist_risk

    factors = [
        {
            "factor": "Rainfall Intensity (24h & 72h)",
            "input_summary": f"{r24:.1f} mm / 24h, {r72:.1f} mm / 72h",
            "sub_score": round(rain_risk, 1),
            "weight": 0.32,
            "weighted_points": round(rain_risk * 0.32, 2),
            "note": _rainfall_note(r24, r72),
        },
        {
            "factor": "Elevation & Slope Vulnerability",
            "input_summary": f"{elev:.1f} m elev, {slope:.1f}° slope",
            "sub_score": round(topo_risk, 1),
            "weight": 0.20,
            "weighted_points": round(topo_risk * 0.20, 2),
            "note": _topo_note(elev, slope),
        },
        {
            "factor": "River & Waterbody Proximity",
            "input_summary": f"{river_dist:.2f} km from nearest channel",
            "sub_score": round(river_risk, 1),
            "weight": 0.18,
            "weighted_points": round(river_risk * 0.18, 2),
            "note": _river_note(river_dist),
        },
        {
            "factor": "Drainage Infrastructure Deficit",
            "input_summary": f"Drainage capacity {drainage:.0f}/100",
            "sub_score": round(drainage_risk, 1),
            "weight": 0.16,
            "weighted_points": round(drainage_risk * 0.16, 2),
            "note": _drainage_note(drainage),
        },
        {
            "factor": "Soil Saturation & Flood History",
            "input_summary": f"{soil:.0f}% soil moisture, {int(round(hist))} events/5yr",
            "sub_score": round(antecedent_risk, 1),
            "weight": 0.14,
            "weighted_points": round(antecedent_risk * 0.14, 2),
            "note": _history_note(soil, hist),
        },
    ]

    total_score = round(
        max(0.0, min(100.0, sum(item["weighted_points"] for item in factors))),
        1,
    )
    cat = categorize_risk(total_score)

    provided_count = len(raw_inputs) - len(missing_fields)
    availability_pct = round((provided_count / len(raw_inputs)) * 100.0, 0)
    if provided_count >= 7:
        confidence_label = "High Input Completeness (Heuristic Estimate)"
    elif provided_count >= 4:
        confidence_label = "Moderate Input Completeness (Partial Defaults Used)"
    else:
        confidence_label = "Low Input Completeness (Heavy Reliance on Defaults)"

    sorted_factors = sorted(factors, key=lambda x: x["weighted_points"], reverse=True)
    summary_reasons = [
        f"{item['factor']} (+{item['weighted_points']:.1f} pts): {item['note']}"
        for item in sorted_factors[:3]
    ]

    return {
        "risk_score": total_score,
        "risk_category": cat["label"],
        "category_meta": cat,
        "factors": factors,
        "summary_reasons": summary_reasons,
        "provided_count": provided_count,
        "total_inputs": len(raw_inputs),
        "missing_fields": missing_fields,
        "data_availability_pct": availability_pct,
        "confidence_label": confidence_label,
        "estimation_method": "Transparent Weighted-Risk Estimation Engine (Heuristic — Not a Validated ML Model)",
        "resolved_inputs": {
            "rainfall_24h_mm": r24,
            "rainfall_72h_mm": r72,
            "elevation_m": elev,
            "slope_deg": slope,
            "river_distance_km": river_dist,
            "drainage_score": drainage,
            "soil_moisture_pct": soil,
            "historical_floods_5yr": int(round(hist)),
        },
    }


def _rainfall_note(r24: float, r72: float) -> str:
    if r24 >= 140 or r72 >= 280:
        return "Extreme rainfall accumulation sharply elevates surface runoff and flash-flood pressure."
    if r24 >= 75 or r72 >= 160:
        return "Heavy rainfall increases storm-drain load and runoff volume."
    if r24 >= 30:
        return "Moderate rainfall; localized waterlogging possible in poor-drainage pockets."
    return "Light rainfall currently exerts minimal hydrological stress."


def _topo_note(elev: float, slope: float) -> str:
    if elev <= 15 and slope <= 1.2:
        return "Very low elevation and flat terrain slow natural water runoff and promote pooling."
    if elev <= 40:
        return "Low-lying elevation increases susceptibility to accumulation during sustained rain."
    if slope <= 1.0:
        return "Flat gradient limits gravity-assisted drainage."
    return "Higher elevation and terrain slope aid natural runoff dispersal."


def _river_note(river_dist: float) -> str:
    if river_dist <= 1.0:
        return "Close proximity to river/waterbody creates high bank-overflow exposure."
    if river_dist <= 2.5:
        return "Moderate distance from river channel; floodplain spillover remains plausible."
    return "Relatively distant from major river channels."


def _drainage_note(drainage: float) -> str:
    if drainage < 35:
        return "Weak drainage capacity substantially slows stormwater evacuation."
    if drainage < 60:
        return "Moderate drainage capacity may bottleneck during intense cloudbursts."
    return "Good drainage capacity helps mitigate rapid surface pooling."


def _history_note(soil: float, hist: float) -> str:
    if soil >= 75 or hist >= 4:
        return "Saturated soils and frequent prior floods indicate persistent basin vulnerability."
    if soil >= 55 or hist >= 2:
        return "Moderate soil moisture and past incidents suggest recurring seasonal exposure."
    return "Dry-to-normal antecedent soil conditions provide some infiltration buffer."


def score_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Apply the transparent weighted-risk engine across a DataFrame of locations."""
    if df is None or df.empty:
        return pd.DataFrame()

    enriched = df.copy()
    scores: List[float] = []
    categories: List[str] = []
    colors: List[str] = []
    confidences: List[str] = []
    top_reasons: List[str] = []

    for _, row in enriched.iterrows():
        res = calculate_flood_risk(
            rainfall_24h_mm=row.get("rainfall_24h_mm"),
            rainfall_72h_mm=row.get("rainfall_72h_mm"),
            elevation_m=row.get("elevation_m"),
            slope_deg=row.get("slope_deg"),
            river_distance_km=row.get("river_distance_km"),
            drainage_score=row.get("drainage_score"),
            soil_moisture_pct=row.get("soil_moisture_pct"),
            historical_floods_5yr=row.get("historical_floods_5yr"),
        )
        scores.append(res["risk_score"])
        categories.append(res["risk_category"])
        colors.append(res["category_meta"]["color"])
        confidences.append(res["confidence_label"])
        top_reasons.append(res["summary_reasons"][0] if res["summary_reasons"] else "")

    enriched["risk_score"] = scores
    enriched["risk_category"] = categories
    enriched["risk_color"] = colors
    enriched["confidence_label"] = confidences
    enriched["primary_driver"] = top_reasons
    return enriched


def fit_demo_baseline_model(df: pd.DataFrame) -> Optional[Dict[str, Any]]:
    """
    Fit an experimental RandomForestRegressor on the sample dataset solely for
    comparative visualization. Explicitly NOT a validated real-world ML model.
    """
    if df is None or df.empty or len(df) < 8:
        return None

    scored = score_dataframe(df)
    clean = scored.dropna(subset=FEATURE_COLUMNS + ["risk_score"]).copy()
    if len(clean) < 8:
        return None

    X = clean[FEATURE_COLUMNS].astype(float)
    y = clean["risk_score"].astype(float)

    model = RandomForestRegressor(n_estimators=120, max_depth=6, random_state=42)
    model.fit(X, y)

    importances = dict(zip(FEATURE_COLUMNS, model.feature_importances_))
    return {
        "model": model,
        "n_samples": len(clean),
        "feature_importances": importances,
        "disclaimer": (
            "Experimental RandomForestRegressor fit ONLY to the synthetic/sample "
            "monitoring baseline (not trained on validated historical disaster claims). "
            "Displayed strictly for educational comparison against the transparent heuristic engine."
        ),
    }


def predict_demo_ml_comparison(
    model_bundle: Optional[Dict[str, Any]],
    resolved_inputs: Dict[str, Any],
) -> Optional[Dict[str, Any]]:
    """Run the experimental demo RandomForest fit on a single location feature dictionary."""
    if not model_bundle or "model" not in model_bundle:
        return None
    X_row = pd.DataFrame([{col: float(resolved_inputs[col]) for col in FEATURE_COLUMNS}])
    pred = float(model_bundle["model"].predict(X_row)[0])
    pred = round(max(0.0, min(100.0, pred)), 1)
    return {
        "demo_ml_score": pred,
        "demo_ml_category": categorize_risk(pred)["label"],
        "n_samples": model_bundle["n_samples"],
        "disclaimer": model_bundle["disclaimer"],
        "feature_importances": model_bundle["feature_importances"],
    }
