"""
FloodMind — Hyperlocal Flood Prediction & AI-Powered Disaster Intelligence System

Streamlit Community Cloud–ready entry point.
Run locally with: streamlit run app.py
Zero external AI API keys required.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from streamlit_folium import st_folium

from modules.alerts import evaluate_risk_thresholds
from modules.database import (
    add_road_closure,
    get_alerts_df,
    get_locations_df,
    get_report_image,
    get_reports_df,
    get_road_closures_df,
    init_db,
    save_prediction,
    submit_report,
    update_alert_status,
    update_report_status,
)
from modules.flood_map import build_flood_risk_map
from modules.prediction import (
    calculate_flood_risk,
    categorize_risk,
    fit_demo_baseline_model,
    predict_demo_ml_comparison,
)
from modules.route_analysis import analyze_route_corridor
from modules.satellite import (
    analyze_satellite_image,
    generate_synthetic_demo_scene,
    inspect_uploaded_raster,
)
from modules.weather import PRESET_CITIES, fetch_weather_forecast, geocode_location

PROJECT_ROOT = Path(__file__).resolve().parent
LOGO_PATH = PROJECT_ROOT / "assets" / "logo.png"

RISK_COLOR_MAP = {
    "Low": "#16A34A",
    "Moderate": "#EAB308",
    "High": "#EA580C",
    "Very High": "#DC2626",
}


def _stretch_kw() -> Dict[str, Any]:
    """Use width='stretch' on Streamlit >= 1.50 and use_container_width=True on older versions."""
    try:
        parts = [int(p) for p in st.__version__.split(".")[:2]]
        if (parts[0], parts[1]) >= (1, 50):
            return {"width": "stretch"}
    except Exception:
        pass
    return {"use_container_width": True}


def inject_custom_css() -> None:
    st.markdown(
        """
        <style>
        /* Global light-grey workspace & typography */
        .stApp {
            background-color: #F4F7FA;
            color: #0F172A;
        }
        /* Dark Navy Sidebar */
        section[data-testid="stSidebar"] {
            background: linear-gradient(180deg, #0B1E36 0%, #0F2942 100%);
            color: #F8FAFC;
        }
        section[data-testid="stSidebar"] * {
            color: #E2E8F0;
        }
        section[data-testid="stSidebar"] .stRadio label {
            padding: 6px 10px;
            border-radius: 8px;
            transition: background 0.15s ease;
        }
        section[data-testid="stSidebar"] .stRadio label:hover {
            background-color: rgba(20, 184, 166, 0.16);
        }
        /* Hero Header Banner */
        .fm-hero {
            background: linear-gradient(135deg, #0B1E36 0%, #0F2942 65%, #0D4F5C 100%);
            color: #FFFFFF;
            padding: 1.35rem 1.65rem;
            border-radius: 12px;
            border-left: 6px solid #14B8A6;
            margin-bottom: 1.15rem;
            box-shadow: 0 4px 14px rgba(11, 30, 54, 0.12);
        }
        .fm-hero h1 {
            color: #FFFFFF !important;
            margin: 0 0 0.25rem 0;
            font-size: 1.75rem;
            font-weight: 700;
        }
        .fm-hero p {
            color: #CBD5E1;
            margin: 0;
            font-size: 0.96rem;
        }
        /* KPI Metric Cards */
        .fm-card {
            background-color: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-top: 4px solid #0D9488;
            border-radius: 10px;
            padding: 0.95rem 1.1rem;
            box-shadow: 0 2px 6px rgba(15, 23, 42, 0.04);
            height: 100%;
        }
        .fm-card-label {
            font-size: 0.78rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            color: #64748B;
            margin-bottom: 0.3rem;
        }
        .fm-card-value {
            font-size: 1.65rem;
            font-weight: 700;
            color: #0B1E36;
            line-height: 1.2;
        }
        .fm-card-sub {
            font-size: 0.8rem;
            color: #475569;
            margin-top: 0.3rem;
        }
        /* Risk Badges */
        .fm-badge {
            display: inline-block;
            padding: 0.22rem 0.65rem;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 700;
            letter-spacing: 0.02em;
        }
        .fm-badge-low { background: #DCFCE7; color: #166534; border: 1px solid #86EFAC; }
        .fm-badge-moderate { background: #FEF9C3; color: #854D0E; border: 1px solid #FDE047; }
        .fm-badge-high { background: #FFEDD5; color: #9A3412; border: 1px solid #FDBA74; }
        .fm-badge-very-high { background: #FEE2E2; color: #991B1B; border: 1px solid #FCA5A5; }
        .fm-badge-demo { background: #E2E8F0; color: #1E293B; border: 1px solid #CBD5E1; }
        .fm-badge-teal { background: #CCFBF1; color: #115E59; border: 1px solid #5EEAD4; }
        /* Alert / Report Panels */
        .fm-panel {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 10px;
            padding: 0.95rem 1.1rem;
            margin-bottom: 0.75rem;
            box-shadow: 0 1px 4px rgba(15, 23, 42, 0.04);
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def risk_badge_html(category: str) -> str:
    cls_map = {
        "Low": "fm-badge-low",
        "Moderate": "fm-badge-moderate",
        "High": "fm-badge-high",
        "Very High": "fm-badge-very-high",
    }
    cls = cls_map.get(category, "fm-badge-demo")
    return f'<span class="fm-badge {cls}">{category} Risk</span>'


def render_hero(title: str, subtitle: str) -> None:
    st.markdown(
        f"""
        <div class="fm-hero">
            <h1>{title}</h1>
            <p>{subtitle}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_card(label: str, value: str, sub: str = "", border_color: str = "#0D9488") -> None:
    st.markdown(
        f"""
        <div class="fm-card" style="border-top-color: {border_color};">
            <div class="fm-card-label">{label}</div>
            <div class="fm-card-value">{value}</div>
            <div class="fm-card-sub">{sub}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# PAGE 1: HOME DASHBOARD
# ---------------------------------------------------------------------------
def page_home_dashboard() -> None:
    render_hero(
        "FloodMind Disaster Intelligence Overview",
        "Hyperlocal flood-risk monitoring, rainfall diagnostics, and early warning summary — running 100% locally without paid AI APIs.",
    )

    locs_df = get_locations_df()
    alerts_df = get_alerts_df()
    reports_df = get_reports_df()

    if locs_df.empty:
        st.warning("No monitored locations found in the database. Run an analysis in AI Flood Prediction to add records.")
        return

    total_locs = len(locs_df)
    demo_count = int((locs_df["is_demo"] == 1).sum()) if "is_demo" in locs_df.columns else 0
    user_count = total_locs - demo_count
    high_risk_df = locs_df[locs_df["risk_category"].isin(["High", "Very High"])]
    very_high_count = int((locs_df["risk_category"] == "Very High").sum())
    avg_rain_24 = float(locs_df["rainfall_24h_mm"].fillna(0).mean())
    max_rain_24 = float(locs_df["rainfall_24h_mm"].fillna(0).max())
    active_alerts_df = alerts_df[alerts_df["status"] == "Active"] if not alerts_df.empty else pd.DataFrame()

    st.info(
        f"Dataset Scope: Showing **{total_locs} locations** ({demo_count} preloaded DEMO baseline stations, "
        f"{user_count} user-submitted analyses). Baseline records are clearly marked as **DEMO DATA**."
    )

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_kpi_card("Locations Analysed", f"{total_locs}", f"{demo_count} demo · {user_count} custom", "#0D9488")
    with c2:
        render_kpi_card(
            "High / Very High Risk",
            f"{len(high_risk_df)}",
            f"{very_high_count} Very High critical zones",
            "#DC2626" if very_high_count > 0 else "#EA580C",
        )
    with c3:
        render_kpi_card(
            "24h Rainfall Summary",
            f"{avg_rain_24:.1f} mm avg",
            f"Peak monitored: {max_rain_24:.1f} mm / 24h",
            "#0284C7",
        )
    with c4:
        pending_rep = int((reports_df["status"] != "Verified").sum()) if not reports_df.empty else 0
        render_kpi_card(
            "Active In-App Alerts",
            f"{len(active_alerts_df)}",
            f"{pending_rep} pending community reports",
            "#EA580C" if len(active_alerts_df) > 0 else "#16A34A",
        )

    st.markdown("### Risk Distribution & Priority Zones")
    col_left, col_right = st.columns([1, 1.35])

    with col_left:
        cat_order = ["Very High", "High", "Moderate", "Low"]
        cat_counts = (
            locs_df["risk_category"]
            .value_counts()
            .reindex(cat_order, fill_value=0)
            .reset_index()
        )
        cat_counts.columns = ["Risk Category", "Count"]
        fig_donut = px.pie(
            cat_counts,
            names="Risk Category",
            values="Count",
            hole=0.52,
            color="Risk Category",
            color_discrete_map=RISK_COLOR_MAP,
            title="Flood Risk Category Breakdown",
        )
        fig_donut.update_layout(margin=dict(t=45, b=15, l=10, r=10), height=350)
        st.plotly_chart(fig_donut, **_stretch_kw())

    with col_right:
        top10 = locs_df.sort_values("risk_score", ascending=False).head(10).sort_values("risk_score", ascending=True)
        fig_bar = px.bar(
            top10,
            x="risk_score",
            y="location_name",
            orientation="h",
            color="risk_category",
            color_discrete_map=RISK_COLOR_MAP,
            text="risk_score",
            title="Top 10 Highest-Risk Monitored Locations (0–100 Score)",
            labels={"risk_score": "Flood Risk Score", "location_name": ""},
        )
        fig_bar.update_traces(texttemplate="%{text:.1f}", textposition="outside")
        fig_bar.update_layout(
            xaxis_range=[0, 108],
            margin=dict(t=45, b=15, l=10, r=20),
            height=350,
            showlegend=True,
        )
        st.plotly_chart(fig_bar, **_stretch_kw())

    col_a, col_b = st.columns([1.2, 1])
    with col_a:
        st.markdown("### Rainfall vs. Computed Risk Score")
        fig_scatter = px.scatter(
            locs_df,
            x="rainfall_24h_mm",
            y="risk_score",
            color="risk_category",
            color_discrete_map=RISK_COLOR_MAP,
            size="rainfall_72h_mm",
            hover_name="location_name",
            labels={
                "rainfall_24h_mm": "24-Hour Rainfall (mm)",
                "risk_score": "Risk Score (0–100)",
            },
        )
        fig_scatter.update_layout(margin=dict(t=20, b=15, l=10, r=10), height=320)
        st.plotly_chart(fig_scatter, **_stretch_kw())

    with col_b:
        st.markdown("### Recent In-App Alerts")
        if active_alerts_df.empty:
            st.success("No active flood alerts currently triggered.")
        else:
            for _, row in active_alerts_df.head(4).iterrows():
                badge = risk_badge_html(str(row["risk_level"]))
                demo_tag = (
                    '<span class="fm-badge fm-badge-demo">DEMO</span>'
                    if int(row.get("is_demo", 0)) == 1
                    else ""
                )
                st.markdown(
                    f"""
                    <div class="fm-panel">
                        <div style="display:flex;justify-content:space-between;align-items:center;">
                            <strong>{row['location_name']}</strong>
                            <span>{badge} {demo_tag}</span>
                        </div>
                        <div style="font-size:0.84rem;color:#334155;margin-top:4px;">
                            <b>{row['alert_type']}</b> · Score: {float(row['risk_score']):.1f}/100<br>
                            {row['reason']}
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

    with st.expander("View Full High-Risk Locations Table"):
        display_cols = [
            "location_name",
            "region",
            "risk_score",
            "risk_category",
            "rainfall_24h_mm",
            "elevation_m",
            "river_distance_km",
            "drainage_score",
            "data_source",
        ]
        avail_cols = [c for c in display_cols if c in high_risk_df.columns]
        st.dataframe(high_risk_df[avail_cols], hide_index=True, **_stretch_kw())


# ---------------------------------------------------------------------------
# PAGE 2: AI FLOOD PREDICTION
# ---------------------------------------------------------------------------
def page_ai_flood_prediction() -> None:
    render_hero(
        "AI Flood Prediction & Risk Explainability Engine",
        "Local hydro-topographic risk calculation with full factor transparency, missing-data handling, and zero external AI API keys.",
    )

    locs_df = get_locations_df()
    preset_names = ["Custom Location"] + locs_df["location_name"].dropna().tolist()

    col_sel, col_live = st.columns([1.4, 1])
    with col_sel:
        selected_preset = st.selectbox("Select a monitored preset or enter custom parameters:", preset_names)

    preset_row = None
    if selected_preset != "Custom Location":
        matches = locs_df[locs_df["location_name"] == selected_preset]
        if not matches.empty:
            preset_row = matches.iloc[0]

    # Default values from selected preset or clean neutral defaults
    def _val(col: str, fallback: float) -> float:
        if preset_row is not None and pd.notna(preset_row.get(col)):
            return float(preset_row[col])
        return fallback

    default_name = "" if selected_preset == "Custom Location" else str(selected_preset)
    default_region = "" if preset_row is None else str(preset_row.get("region", ""))
    default_lat = 19.0760 if preset_row is None or pd.isna(preset_row.get("latitude")) else float(preset_row["latitude"])
    default_lon = 72.8777 if preset_row is None or pd.isna(preset_row.get("longitude")) else float(preset_row["longitude"])

    with col_live:
        st.markdown("**Optional Live Weather Pre-Fill (Open-Meteo, No Key)**")
        fetch_city_btn = st.button("Fetch Live Rainfall & Elevation for Coordinates", **_stretch_kw())

    if fetch_city_btn:
        w = fetch_weather_forecast(default_lat, default_lon, default_name or "Selected Coordinates")
        st.session_state["pred_live_weather"] = w
        if w["is_fallback"]:
            st.warning(w["error_note"])
        else:
            st.success(
                f"Fetched Open-Meteo data: next 24h forecast rain = {w['rain_next_24h_mm']} mm, "
                f"72h = {w['rain_next_72h_mm']} mm."
            )

    live_w = st.session_state.get("pred_live_weather")
    rain24_init = float(live_w["rain_next_24h_mm"]) if live_w and not live_w["is_fallback"] else _val("rainfall_24h_mm", 85.0)
    rain72_init = float(live_w["rain_next_72h_mm"]) if live_w and not live_w["is_fallback"] else _val("rainfall_72h_mm", 180.0)
    elev_init = (
        float(live_w["elevation_m"])
        if live_w and not live_w["is_fallback"] and live_w.get("elevation_m") is not None
        else _val("elevation_m", 18.0)
    )

    with st.form("prediction_form"):
        st.markdown("#### 1. Location Details")
        lc1, lc2, lc3, lc4 = st.columns([1.6, 1.2, 0.8, 0.8])
        loc_name = lc1.text_input("Location Name", value=default_name or "Riverside Sector A")
        region_name = lc2.text_input("Region / State / Country", value=default_region or "Custom Basin")
        lat_in = lc3.number_input("Latitude", min_value=-90.0, max_value=90.0, value=default_lat, format="%.4f")
        lon_in = lc4.number_input("Longitude", min_value=-180.0, max_value=180.0, value=default_lon, format="%.4f")

        st.markdown("#### 2. Hydrological & Topographic Parameters")
        st.caption("Uncheck any sensor checkbox if that measurement is unavailable — FloodMind will apply neutral defaults and lower the input-completeness indicator.")

        p1, p2, p3, p4 = st.columns(4)
        with p1:
            has_rain24 = st.checkbox("24h Rainfall Known", value=True)
            rain_24 = st.number_input("24h Rainfall (mm)", min_value=0.0, max_value=1000.0, value=rain24_init, step=5.0)
            has_rain72 = st.checkbox("72h Rainfall Known", value=True)
            rain_72 = st.number_input("72h Rainfall (mm)", min_value=0.0, max_value=2000.0, value=max(rain24_init, rain72_init), step=10.0)
        with p2:
            has_elev = st.checkbox("Elevation Known", value=True)
            elev_m = st.number_input("Elevation (m)", min_value=-5.0, max_value=6000.0, value=elev_init, step=2.0)
            has_slope = st.checkbox("Terrain Slope Known", value=True)
            slope_deg = st.number_input("Slope (degrees)", min_value=0.0, max_value=60.0, value=_val("slope_deg", 1.2), step=0.2)
        with p3:
            has_river = st.checkbox("River Distance Known", value=True)
            river_km = st.number_input("Distance to River (km)", min_value=0.0, max_value=100.0, value=_val("river_distance_km", 1.1), step=0.2)
            has_drain = st.checkbox("Drainage Capacity Known", value=True)
            drain_score = st.slider("Drainage Capacity (0=Poor, 100=Excellent)", 0, 100, int(_val("drainage_score", 42)))
        with p4:
            has_soil = st.checkbox("Soil Moisture Known", value=True)
            soil_pct = st.slider("Soil Saturation (%)", 0, 100, int(_val("soil_moisture_pct", 72)))
            has_hist = st.checkbox("Flood History Known", value=True)
            hist_cnt = st.number_input("Historical Floods (Last 5 yrs)", min_value=0, max_value=30, value=int(_val("historical_floods_5yr", 3)), step=1)

        opt1, opt2 = st.columns(2)
        compare_demo_ml = opt1.checkbox(
            "Also show Experimental Demo Scikit-Learn Comparison (fit on sample CSV only — NOT validated ML)",
            value=False,
        )
        save_to_db = opt2.checkbox("Save this analysis to FloodMind dashboard & map", value=True)

        submitted = st.form_submit_button("Run Flood Risk Analysis", type="primary", **_stretch_kw())

    if submitted or "last_prediction" not in st.session_state:
        result = calculate_flood_risk(
            rainfall_24h_mm=rain_24 if has_rain24 else None,
            rainfall_72h_mm=rain_72 if has_rain72 else None,
            elevation_m=elev_m if has_elev else None,
            slope_deg=slope_deg if has_slope else None,
            river_distance_km=river_km if has_river else None,
            drainage_score=drain_score if has_drain else None,
            soil_moisture_pct=soil_pct if has_soil else None,
            historical_floods_5yr=hist_cnt if has_hist else None,
        )
        st.session_state["last_prediction"] = {
            "location_name": loc_name,
            "region": region_name,
            "result": result,
        }
        if submitted and save_to_db:
            save_prediction(
                location_name=loc_name,
                region=region_name,
                latitude=lat_in,
                longitude=lon_in,
                prediction_result=result,
            )
            st.success(f"Saved analysis for **{loc_name}** to local SQLite database.")

    pred_pack = st.session_state["last_prediction"]
    res = pred_pack["result"]
    cat_meta = res["category_meta"]

    st.markdown("---")
    st.markdown(f"### Assessment Result: {pred_pack['location_name']}")
    st.info(
        f"**Methodology Transparency:** {res['estimation_method']}. "
        "No external LLM or paid AI service is used."
    )

    m1, m2, m3, m4 = st.columns(4)
    with m1:
        render_kpi_card("Flood Risk Score", f"{res['risk_score']:.1f} / 100", "Weighted 0–100 scale", cat_meta["color"])
    with m2:
        render_kpi_card("Risk Category", res["risk_category"], "Threshold classification", cat_meta["color"])
    with m3:
        render_kpi_card(
            "Data Availability",
            f"{res['data_availability_pct']:.0f}%",
            f"{res['provided_count']}/{res['total_inputs']} parameters supplied",
            "#0D9488",
        )
    with m4:
        render_kpi_card("Data Quality Indicator", res["confidence_label"].split("(")[0].strip(), res["confidence_label"], "#0284C7")

    if res["missing_fields"]:
        st.warning(
            "Missing sensor inputs defaulted to neutral baseline values: "
            + ", ".join(res["missing_fields"])
        )

    left_r, right_r = st.columns([1.15, 1])
    with left_r:
        factors_df = pd.DataFrame(res["factors"])
        fig_f = px.bar(
            factors_df,
            x="weighted_points",
            y="factor",
            orientation="h",
            text="weighted_points",
            color="sub_score",
            color_continuous_scale=["#16A34A", "#EAB308", "#EA580C", "#DC2626"],
            title="Factor Contributions to Total Risk Score",
            labels={"weighted_points": "Weighted Points Contributed", "factor": ""},
        )
        fig_f.update_traces(texttemplate="+%{text:.1f} pts", textposition="outside")
        fig_f.update_layout(margin=dict(t=40, b=10, l=10, r=25), height=320)
        st.plotly_chart(fig_f, **_stretch_kw())

    with right_r:
        st.markdown("#### Why This Location Received This Score")
        for reason in res["summary_reasons"]:
            st.markdown(f"- {reason}")
        st.markdown(f"**Recommended Action:** {cat_meta['guidance']}")

    st.dataframe(
        factors_df[["factor", "input_summary", "sub_score", "weight", "weighted_points", "note"]].rename(
            columns={
                "factor": "Risk Factor",
                "input_summary": "Inputs Used",
                "sub_score": "Factor Score (0–100)",
                "weight": "Weight",
                "weighted_points": "Points Added",
                "note": "Hydrological Interpretation",
            }
        ),
        hide_index=True,
        **_stretch_kw(),
    )

    if compare_demo_ml:
        bundle = fit_demo_baseline_model(locs_df)
        ml_comp = predict_demo_ml_comparison(bundle, res["resolved_inputs"])
        if ml_comp:
            st.warning(f"**Experimental Demo Comparison Only:** {ml_comp['disclaimer']}")
            mc1, mc2 = st.columns(2)
            mc1.metric(
                "Experimental Demo RandomForest Estimate",
                f"{ml_comp['demo_ml_score']} / 100 ({ml_comp['demo_ml_category']})",
                delta=f"{ml_comp['demo_ml_score'] - res['risk_score']:+.1f} vs heuristic",
            )
            imp_df = pd.DataFrame(
                [
                    {"Feature": k, "Importance": round(v, 3)}
                    for k, v in ml_comp["feature_importances"].items()
                ]
            ).sort_values("Importance", ascending=False)
            mc2.dataframe(imp_df, hide_index=True, **_stretch_kw())


# ---------------------------------------------------------------------------
# PAGE 3: INTERACTIVE FLOOD RISK MAP
# ---------------------------------------------------------------------------
def page_interactive_map() -> None:
    render_hero(
        "Interactive Hyperlocal Flood Risk Map",
        "Geospatial view of risk zones, verified road closures, and community reports using Folium.",
    )

    st.warning(
        "**DEMO DATA NOTICE:** Preloaded monitoring points, baseline road closures, and initial reports "
        "represent sample demonstration data. User-submitted predictions and reports are tagged separately."
    )

    locs_df = get_locations_df()
    closures_df = get_road_closures_df()
    reports_df = get_reports_df()

    fc1, fc2, fc3, fc4 = st.columns([1.2, 1.1, 1, 1])
    risk_filter = fc1.multiselect(
        "Filter Risk Levels",
        ["Very High", "High", "Moderate", "Low"],
        default=["Very High", "High", "Moderate", "Low"],
    )
    source_filter = fc2.selectbox("Data Source Filter", ["All Locations", "Demo Baseline Only", "User Analyses Only"])
    show_zones = fc3.checkbox("Show Risk Radius Zones", value=True)
    show_heatmap = fc3.checkbox("Show Risk Heatmap", value=False)
    show_closures = fc4.checkbox("Overlay Road Closures", value=True)
    show_reports = fc4.checkbox("Overlay Community Reports", value=True)

    filtered = locs_df.copy()
    if not filtered.empty:
        if risk_filter:
            filtered = filtered[filtered["risk_category"].isin(risk_filter)]
        else:
            filtered = filtered.iloc[0:0]

        if source_filter == "Demo Baseline Only":
            filtered = filtered[filtered["is_demo"] == 1]
        elif source_filter == "User Analyses Only":
            filtered = filtered[filtered["is_demo"] == 0]

    fmap, plotted_count = build_flood_risk_map(
        locations_df=filtered,
        closures_df=closures_df,
        reports_df=reports_df,
        show_heatmap=show_heatmap,
        show_closures=show_closures,
        show_reports=show_reports,
        show_risk_zones=show_zones,
    )

    if fmap is None or plotted_count == 0:
        st.info(
            "No locations with valid latitude/longitude coordinates match your current filters. "
            "Adjust the filters above or add a geocoded analysis in AI Flood Prediction."
        )
    else:
        st.caption(f"Displaying **{plotted_count}** mapped location(s). Click any marker for details.")
        try:
            st_folium(fmap, height=540, use_container_width=True, returned_objects=[])
        except Exception as exc:
            st.error(f"Map widget encountered a rendering issue ({exc}). Showing tabular fallback below.")

    with st.expander("Tabular View of Mapped Locations"):
        if filtered.empty:
            st.write("No rows match the selected filters.")
        else:
            cols = [
                "location_name",
                "region",
                "latitude",
                "longitude",
                "risk_score",
                "risk_category",
                "data_source",
            ]
            st.dataframe(filtered[[c for c in cols if c in filtered.columns]], hide_index=True, **_stretch_kw())


# ---------------------------------------------------------------------------
# PAGE 4: WEATHER AND RAINFALL MONITORING
# ---------------------------------------------------------------------------
def page_weather_monitoring() -> None:
    render_hero(
        "Weather & Rainfall Monitoring",
        "Real-time conditions and 72-hour precipitation forecasts powered by Open-Meteo public APIs (no API key required).",
    )

    mode = st.radio(
        "Location Lookup Mode",
        ["Preset Monitoring Cities", "Search City Name (Open-Meteo Geocoding)", "Enter Coordinates Directly"],
        horizontal=True,
    )

    target_lat, target_lon, target_label = 19.0760, 72.8777, "Mumbai, India"

    if mode == "Preset Monitoring Cities":
        names = [c["name"] for c in PRESET_CITIES]
        choice = st.selectbox("Select City", names)
        city_obj = next(c for c in PRESET_CITIES if c["name"] == choice)
        target_lat, target_lon, target_label = city_obj["lat"], city_obj["lon"], city_obj["name"]

    elif mode == "Search City Name (Open-Meteo Geocoding)":
        sc1, sc2 = st.columns([2.5, 1])
        query = sc1.text_input("Enter city or town name", value="Guwahati")
        if sc2.button("Search Location", **_stretch_kw()):
            geo = geocode_location(query)
            st.session_state["geo_results"] = geo
        geo_state = st.session_state.get("geo_results")
        if geo_state:
            if geo_state["ok"] and geo_state["results"]:
                opts = [
                    f"{r['name']}, {r['admin1']} ({r['country']}) [{r['latitude']:.2f}, {r['longitude']:.2f}]"
                    for r in geo_state["results"]
                ]
                idx = st.selectbox("Select matched location", range(len(opts)), format_func=lambda i: opts[i])
                chosen = geo_state["results"][idx]
                target_lat = chosen["latitude"]
                target_lon = chosen["longitude"]
                target_label = f"{chosen['name']}, {chosen['country']}"
            elif geo_state["error"]:
                st.warning(geo_state["error"])
                target_label = f"{query} (Default Coordinates Fallback)"
    else:
        cc1, cc2, cc3 = st.columns(3)
        target_label = cc1.text_input("Location Label", value="Custom Weather Station")
        target_lat = cc2.number_input("Latitude", min_value=-90.0, max_value=90.0, value=25.5941, format="%.4f")
        target_lon = cc3.number_input("Longitude", min_value=-180.0, max_value=180.0, value=85.1376, format="%.4f")

    simulate_offline = st.checkbox("Test Offline / API Failure Fallback Mode", value=False)

    if simulate_offline:
        from modules.weather import _build_fallback_weather
        weather = _build_fallback_weather(
            target_lat, target_lon, target_label, "Simulated offline test mode enabled"
        )
    else:
        weather = fetch_weather_forecast(target_lat, target_lon, target_label)

    if weather["is_fallback"]:
        st.warning(f"**{weather['source']}** — {weather['error_note']}")
    else:
        st.success(f"Connected to **{weather['source']}** · Location: **{weather['location_label']}** ({weather['latitude']:.2f}, {weather['longitude']:.2f})")

    cur = weather["current"]
    k1, k2, k3, k4, k5 = st.columns(5)
    with k1:
        render_kpi_card("Temperature", f"{cur.get('temperature_c', 'N/A')} °C", f"Observed: {cur.get('observed_at', '')}", "#0D9488")
    with k2:
        render_kpi_card("Humidity", f"{cur.get('humidity_pct', 'N/A')} %", "Relative humidity", "#0284C7")
    with k3:
        render_kpi_card("Current Rain", f"{cur.get('precipitation_mm', 'N/A')} mm", f"Wind: {cur.get('wind_speed_kmh', 'N/A')} km/h", "#0F2942")
    with k4:
        render_kpi_card("Next 24h Rain", f"{weather['rain_next_24h_mm']} mm", "Forecast cumulative", "#EA580C" if weather["rain_next_24h_mm"] >= 75 else "#0D9488")
    with k5:
        render_kpi_card("Next 72h Rain", f"{weather['rain_next_72h_mm']} mm", "3-day forecast total", "#DC2626" if weather["rain_next_72h_mm"] >= 180 else "#0284C7")

    hourly_df = weather["hourly_df"]
    daily_df = weather["daily_df"]

    ch1, ch2 = st.columns([1.4, 1])
    with ch1:
        if not hourly_df.empty:
            fig_h = go.Figure()
            fig_h.add_trace(
                go.Bar(
                    x=hourly_df["time"],
                    y=hourly_df["precipitation_mm"],
                    name="Precipitation (mm/hr)",
                    marker_color="#0D9488",
                )
            )
            fig_h.add_trace(
                go.Scatter(
                    x=hourly_df["time"],
                    y=hourly_df["humidity_pct"],
                    name="Humidity (%)",
                    yaxis="y2",
                    line=dict(color="#0F2942", width=2),
                )
            )
            fig_h.update_layout(
                title="72-Hour Rainfall & Humidity Outlook",
                yaxis=dict(title="Precipitation (mm)"),
                yaxis2=dict(title="Humidity (%)", overlaying="y", side="right", range=[0, 105]),
                margin=dict(t=45, b=20, l=15, r=15),
                height=360,
                legend=dict(orientation="h", y=1.12),
            )
            st.plotly_chart(fig_h, **_stretch_kw())

    with ch2:
        st.markdown("#### 5-Day Forecast Summary")
        if not daily_df.empty:
            disp_daily = daily_df.copy()
            disp_daily["date"] = pd.to_datetime(disp_daily["date"]).dt.strftime("%Y-%m-%d")
            st.dataframe(
                disp_daily.rename(
                    columns={
                        "date": "Date",
                        "precipitation_sum_mm": "Total Precip (mm)",
                        "temp_max_c": "Max °C",
                        "temp_min_c": "Min °C",
                        "precip_prob_max_pct": "Max Precip Prob %",
                    }
                )[["Date", "Total Precip (mm)", "Max °C", "Min °C", "Max Precip Prob %"]],
                hide_index=True,
                **_stretch_kw(),
            )


# ---------------------------------------------------------------------------
# PAGE 5: SAFE ROUTE ANALYSIS
# ---------------------------------------------------------------------------
def page_route_analysis() -> None:
    render_hero(
        "Flood-Corridor & Safe Route Risk Analysis",
        "Screen travel corridors against monitored flood zones, verified road closures, and community hazard reports.",
    )

    st.error(
        "**CRITICAL SAFETY DISCLAIMER:** FloodMind NEVER guarantees that any route is safe. "
        "Water depth, culvert failures, and flash surges change rapidly between sensor points. "
        "Always obey local emergency services and never drive or walk through floodwater."
    )

    locs_df = get_locations_df()
    closures_df = get_road_closures_df()
    reports_df = get_reports_df()

    valid_locs = locs_df.dropna(subset=["latitude", "longitude"]) if not locs_df.empty else pd.DataFrame()
    loc_options = ["Custom Coordinates"] + (valid_locs["location_name"].tolist() if not valid_locs.empty else [])

    col_s, col_e = st.columns(2)
    with col_s:
        st.markdown("#### Origin / Starting Point")
        s_pick = st.selectbox("Choose Start Preset", loc_options, index=min(1, len(loc_options) - 1), key="route_start_pick")
        if s_pick != "Custom Coordinates" and not valid_locs.empty:
            r = valid_locs[valid_locs["location_name"] == s_pick].iloc[0]
            s_name, s_lat, s_lon = str(r["location_name"]), float(r["latitude"]), float(r["longitude"])
        else:
            s_name = st.text_input("Start Name", value="Start Point")
            s_lat = st.number_input("Start Latitude", value=26.1445, format="%.4f", key="slat")
            s_lon = st.number_input("Start Longitude", value=91.7362, format="%.4f", key="slon")

    with col_e:
        st.markdown("#### Destination")
        e_pick = st.selectbox("Choose Destination Preset", loc_options, index=min(2, len(loc_options) - 1), key="route_end_pick")
        if e_pick != "Custom Coordinates" and not valid_locs.empty:
            r = valid_locs[valid_locs["location_name"] == e_pick].iloc[0]
            e_name, e_lat, e_lon = str(r["location_name"]), float(r["latitude"]), float(r["longitude"])
        else:
            e_name = st.text_input("Destination Name", value="Destination Point")
            e_lat = st.number_input("Destination Latitude", value=26.5775, format="%.4f", key="elat")
            e_lon = st.number_input("Destination Longitude", value=93.1711, format="%.4f", key="elon")

    rc1, rc2 = st.columns(2)
    buffer_km = rc1.slider("Hazard Screening Buffer Radius (km)", 5, 100, 30, step=5)
    try_live_osrm = rc2.checkbox("Attempt Live Road Routing via OSRM (if unavailable, falls back to honest corridor check)", value=True)

    if st.button("Analyse Corridor Flood Hazards", type="primary", **_stretch_kw()):
        analysis = analyze_route_corridor(
            start_name=s_name,
            start_lat=s_lat,
            start_lon=s_lon,
            end_name=e_name,
            end_lat=e_lat,
            end_lon=e_lon,
            locations_df=locs_df,
            closures_df=closures_df,
            reports_df=reports_df,
            buffer_km=float(buffer_km),
            try_live_routing=try_live_osrm,
        )
        st.session_state["last_route_analysis"] = analysis

    analysis = st.session_state.get("last_route_analysis")
    if analysis:
        if not analysis["routing_available"]:
            st.warning(f"**Routing Data Limitation:** {analysis['limitation_reason']}")

        status_color = RISK_COLOR_MAP.get(analysis["status_level"], "#0D9488")
        k1, k2, k3, k4 = st.columns(4)
        with k1:
            render_kpi_card("Corridor Assessment", analysis["status_level"], analysis["corridor_status"], status_color)
        with k2:
            dist_txt = f"{analysis['road_distance_km']} km road" if analysis["routing_available"] else f"{analysis['straight_line_km']} km straight-line"
            render_kpi_card("Reference Span", dist_txt, f"Buffer: {buffer_km} km", "#0284C7")
        with k3:
            render_kpi_card("Flood Zones in Buffer", f"{len(analysis['risk_hits'])}", "Monitored / demo locations", "#EA580C")
        with k4:
            render_kpi_card("Road Closures / Reports", f"{len(analysis['closure_hits'])} / {len(analysis['report_hits'])}", "Closures / Community reports", "#DC2626")

        st.markdown("#### Corridor & Hazard Screening Map")
        try:
            st_folium(analysis["route_map"], height=440, use_container_width=True, returned_objects=[])
        except Exception as exc:
            st.warning(f"Map display unavailable ({exc}). Review hazard tables below.")

        t1, t2, t3 = st.tabs(["Flood Risk Zones Nearby", "Verified Road Closures", "Community Reports Nearby"])
        with t1:
            if analysis["risk_hits"]:
                st.dataframe(pd.DataFrame(analysis["risk_hits"]), hide_index=True, **_stretch_kw())
            else:
                st.info("No monitored FloodMind locations fell inside the selected corridor buffer. Note: absence of sensors does not mean the road is flood-free.")
        with t2:
            if analysis["closure_hits"]:
                st.dataframe(pd.DataFrame(analysis["closure_hits"]), hide_index=True, **_stretch_kw())
            else:
                st.info("No recorded road closures within the corridor buffer.")
        with t3:
            if analysis["report_hits"]:
                st.dataframe(pd.DataFrame(analysis["report_hits"]), hide_index=True, **_stretch_kw())
            else:
                st.info("No community hazard reports within the corridor buffer.")


# ---------------------------------------------------------------------------
# PAGE 6: SATELLITE IMAGE ANALYSIS
# ---------------------------------------------------------------------------
def page_satellite_analysis() -> None:
    render_hero(
        "Satellite & Aerial Flood-Region Image Analysis",
        "Upload RGB imagery for approximate visual OpenCV water segmentation, or multispectral GeoTIFFs for spectral NDWI computation.",
    )

    col_up, col_demo = st.columns([2, 1])
    with col_up:
        uploaded = st.file_uploader(
            "Upload Satellite / Aerial Image (PNG, JPG, JPEG, TIF, TIFF)",
            type=["png", "jpg", "jpeg", "tif", "tiff"],
        )
    with col_demo:
        st.markdown("**Quick Test Option**")
        if st.button("Load Synthetic Demo Aerial Scene", **_stretch_kw()):
            st.session_state["sat_demo_bytes"] = generate_synthetic_demo_scene()
            st.session_state["sat_demo_name"] = "synthetic_flood_demo_rgb.png"

    file_bytes = None
    filename = None
    is_demo_img = False

    if uploaded is not None:
        file_bytes = uploaded.read()
        filename = uploaded.name
    elif "sat_demo_bytes" in st.session_state:
        file_bytes = st.session_state["sat_demo_bytes"]
        filename = st.session_state["sat_demo_name"]
        is_demo_img = True

    if file_bytes is None:
        st.info("Upload an image file above or click **Load Synthetic Demo Aerial Scene** to run OpenCV water-region analysis.")
        return

    inspected = inspect_uploaded_raster(file_bytes, filename or "image.png")
    if not inspected["ok"]:
        st.error(inspected["error"])
        return

    if is_demo_img:
        st.warning("**DEMO IMAGE:** Currently analyzing the built-in synthetic RGB aerial scene.")

    st.caption(f"Loaded: **{filename}** · Dimensions: **{inspected['shape_desc']}**")

    use_ndwi = False
    green_idx = None
    nir_idx = None
    ndwi_thresh = 0.1
    sensitivity = 0.5

    if inspected["is_tiff"] and inspected["band_count"] >= 4:
        st.success(f"Multispectral GeoTIFF detected ({inspected['band_count']} bands). Spectral NDWI is available!")
        use_ndwi = st.checkbox("Compute Spectral NDWI = (Green - NIR) / (Green + NIR)", value=True)
        if use_ndwi:
            b1, b2, b3 = st.columns(3)
            band_indices = list(range(inspected["band_count"]))
            green_idx = b1.selectbox("Green Band Index (0-based)", band_indices, index=min(1, len(band_indices) - 1))
            nir_idx = b2.selectbox("NIR Band Index (0-based)", band_indices, index=min(3, len(band_indices) - 1))
            ndwi_thresh = b3.slider("NDWI Water Threshold", -0.3, 0.6, 0.1, step=0.05)
            if green_idx == nir_idx:
                st.error("Green and NIR band indices must be different.")
                return
    else:
        if inspected["is_tiff"]:
            st.info(
                f"TIFF contains {inspected['band_count']} band(s). Spectral NDWI requires both Green and NIR bands (>=4 bands). "
                "Running **Approximate Visual Analysis** instead."
            )
        sensitivity = st.slider(
            "Visual Water Detection Sensitivity (RGB Heuristic)",
            min_value=0.1,
            max_value=0.9,
            value=0.5,
            step=0.05,
        )

    res = analyze_satellite_image(
        inspected=inspected,
        sensitivity=sensitivity,
        use_ndwi=use_ndwi,
        green_band_idx=green_idx,
        nir_band_idx=nir_idx,
        ndwi_threshold=ndwi_thresh,
    )

    if res["is_ndwi"]:
        st.success(f"**Analysis Mode:** {res['mode']}")
    else:
        st.warning(f"**Analysis Mode:** {res['mode']} — {res['notes']}")

    s1, s2, s3 = st.columns(3)
    with s1:
        render_kpi_card("Flagged Water / Flood Area", f"{res['water_coverage_pct']:.2f}%", "Of visible image frame", "#0D9488")
    with s2:
        render_kpi_card("Detected Regions", f"{res['region_count']}", "Connected OpenCV contours", "#0284C7")
    with s3:
        render_kpi_card("Largest Continuous Region", f"{res['largest_region_pct']:.2f}%", "Largest contiguous polygon", "#EA580C" if res["largest_region_pct"] > 15 else "#0F2942")

    img1, img2, img3 = st.columns(3)
    with img1:
        st.image(res["original_preview"], caption="Original Input Preview", **_stretch_kw())
    with img2:
        st.image(res["overlay_image"], caption="Detected Water / Flood Overlay (Teal + Red Contours)", **_stretch_kw())
    with img3:
        cap = "NDWI Index Map" if res["is_ndwi"] else "Binary Heuristic Water Mask"
        st.image(res["mask_image"], caption=cap, **_stretch_kw())


# ---------------------------------------------------------------------------
# PAGE 7: EARLY WARNING SYSTEM
# ---------------------------------------------------------------------------
def page_early_warning() -> None:
    render_hero(
        "Early Warning System & Threshold Alert Console",
        "Automated in-app flood warnings triggered from risk-score thresholds and hydrological conditions.",
    )

    st.info(
        "**Notification Channel Disclosure:** FloodMind generates and manages alerts **inside this Streamlit application only**. "
        "SMS, email, WhatsApp, and external push notifications are NOT configured and are never claimed to have been sent."
    )

    with st.expander("Run Threshold Alert Evaluation Across All Locations"):
        tc1, tc2, tc3 = st.columns([1, 1, 1])
        high_th = tc1.number_input("High Risk Watch Threshold", min_value=25.0, max_value=85.0, value=50.0, step=5.0)
        crit_th = tc2.number_input("Very High Critical Threshold", min_value=50.0, max_value=95.0, value=75.0, step=5.0)
        if tc3.button("Evaluate Locations & Generate Alerts", type="primary", **_stretch_kw()):
            out = evaluate_risk_thresholds(high_threshold=high_th, critical_threshold=crit_th)
            if out["created_count"] > 0:
                st.success(f"Generated {out['created_count']} new in-app alert(s) out of {out['checked_count']} locations.")
            else:
                st.info(f"Checked {out['checked_count']} locations; all above-threshold locations already have active alerts.")

    alerts_df = get_alerts_df()
    if alerts_df.empty:
        st.info("No alerts currently recorded.")
        return

    active_cnt = int((alerts_df["status"] == "Active").sum())
    crit_cnt = int(((alerts_df["status"] == "Active") & (alerts_df["risk_level"] == "Very High")).sum())
    high_cnt = int(((alerts_df["status"] == "Active") & (alerts_df["risk_level"] == "High")).sum())
    ack_cnt = int((alerts_df["status"] == "Acknowledged").sum())

    a1, a2, a3, a4 = st.columns(4)
    with a1:
        render_kpi_card("Active Alerts", f"{active_cnt}", "Requiring attention", "#EA580C")
    with a2:
        render_kpi_card("Critical (Very High)", f"{crit_cnt}", "Score >= 75", "#DC2626")
    with a3:
        render_kpi_card("Watch (High)", f"{high_cnt}", "Score 50–74.9", "#EA580C")
    with a4:
        render_kpi_card("Acknowledged", f"{ack_cnt}", "Reviewed in console", "#16A34A")

    f1, f2 = st.columns(2)
    status_filter = f1.selectbox("Filter Status", ["Active", "Acknowledged", "All"])
    level_filter = f2.multiselect("Filter Risk Level", ["Very High", "High", "Moderate"], default=["Very High", "High", "Moderate"])

    view_df = alerts_df.copy()
    if status_filter != "All":
        view_df = view_df[view_df["status"] == status_filter]
    if level_filter:
        view_df = view_df[view_df["risk_level"].isin(level_filter)]

    if view_df.empty:
        st.info("No alerts match the selected filter.")
        return

    for _, row in view_df.iterrows():
        badge = risk_badge_html(str(row["risk_level"]))
        demo_tag = '<span class="fm-badge fm-badge-demo">DEMO ALERT</span>' if int(row.get("is_demo", 0)) == 1 else ""
        st.markdown(
            f"""
            <div class="fm-panel">
                <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:6px;">
                    <div><strong>{row['alert_code']} — {row['alert_type']}</strong> · {row['location_name']}</div>
                    <div>{badge} {demo_tag} <span class="fm-badge fm-badge-teal">{row['status']}</span></div>
                </div>
                <div style="font-size:0.88rem;color:#334155;margin-top:6px;">
                    <strong>Score:</strong> {float(row['risk_score']):.1f}/100 · <strong>Created:</strong> {row['created_at']}<br>
                    <strong>Trigger Reason:</strong> {row['reason']}<br>
                    <strong>Recommended Action:</strong> {row['recommended_action']}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        btn_col1, btn_col2 = st.columns([1, 5])
        if row["status"] == "Active":
            if btn_col1.button("Acknowledge", key=f"ack_{row['id']}"):
                update_alert_status(int(row["id"]), "Acknowledged")
                st.rerun()
        else:
            if btn_col1.button("Reopen", key=f"reopen_{row['id']}"):
                update_alert_status(int(row["id"]), "Active")
                st.rerun()


# ---------------------------------------------------------------------------
# PAGE 8: COMMUNITY FLOOD REPORTING
# ---------------------------------------------------------------------------
def page_community_reporting() -> None:
    render_hero(
        "Community Flood Reporting & Citizen Crowdsourcing",
        "Submit local observations with optional photos. All new submissions enter as Pending (Unverified) until reviewed.",
    )

    st.warning(
        "**Verification Policy:** Unverified community reports represent unconfirmed citizen observations "
        "and are visually distinguished from **Verified** emergency records."
    )

    col_form, col_feed = st.columns([1, 1.3])

    with col_form:
        st.markdown("#### Submit New Flood Report")
        with st.form("community_report_form", clear_on_submit=True):
            rep_loc = st.text_input("Location / Street / Landmark *", placeholder="e.g., King's Circle Underpass, Mumbai")
            rc1, rc2 = st.columns(2)
            rep_lat = rc1.number_input("Latitude (optional)", min_value=-90.0, max_value=90.0, value=19.0434, format="%.4f")
            rep_lon = rc2.number_input("Longitude (optional)", min_value=-180.0, max_value=180.0, value=72.8617, format="%.4f")
            rep_type = st.selectbox(
                "Incident Type",
                ["Road Submergence", "Riverbank Overflow", "Blocked Storm Drain", "Flash Runoff", "Embankment Seepage", "Property Waterlogging", "Other"],
            )
            rep_sev = st.selectbox("Observed Severity", ["Moderate", "High", "Very High", "Low"])
            rep_desc = st.text_area("Observation Details *", placeholder="Describe water depth, traffic blockage, or drainage condition...")
            rep_img = st.file_uploader("Optional Photo Evidence (PNG/JPG)", type=["png", "jpg", "jpeg"])

            sub_btn = st.form_submit_button("Submit Community Report", type="primary", **_stretch_kw())

        if sub_btn:
            if not rep_loc.strip() or not rep_desc.strip():
                st.error("Please provide both a Location Name and Observation Details.")
            else:
                img_bytes = rep_img.read() if rep_img is not None else None
                img_name = rep_img.name if rep_img is not None else None
                submit_report(
                    location_name=rep_loc,
                    latitude=rep_lat,
                    longitude=rep_lon,
                    incident_type=rep_type,
                    severity=rep_sev,
                    description=rep_desc,
                    image_name=img_name,
                    image_bytes=img_bytes,
                )
                st.success("Report submitted with status **Pending (Unverified)**.")

    with col_feed:
        st.markdown("#### Community Report Feed")
        reports_df = get_reports_df()
        if reports_df.empty:
            st.info("No community reports submitted yet.")
            return

        status_opt = st.radio("Filter by Verification Status", ["All", "Pending (Unverified)", "Verified"], horizontal=True)
        filtered = reports_df if status_opt == "All" else reports_df[reports_df["status"] == status_opt]

        if filtered.empty:
            st.info("No reports match this status filter.")
        else:
            for _, row in filtered.iterrows():
                is_ver = row["status"] == "Verified"
                status_badge = (
                    '<span class="fm-badge fm-badge-low">Verified</span>'
                    if is_ver
                    else '<span class="fm-badge fm-badge-moderate">Pending (Unverified)</span>'
                )
                sev_badge = risk_badge_html(str(row["severity"]))
                demo_tag = '<span class="fm-badge fm-badge-demo">DEMO</span>' if int(row.get("is_demo", 0)) == 1 else ""

                st.markdown(
                    f"""
                    <div class="fm-panel">
                        <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:6px;">
                            <strong>{row['incident_type']} — {row['location_name']}</strong>
                            <span>{status_badge} {sev_badge} {demo_tag}</span>
                        </div>
                        <div style="font-size:0.86rem;color:#334155;margin-top:6px;">
                            {row['description']}<br>
                            <span style="color:#64748B;">Reported: {row['created_at']} · Coords: ({row['latitude']}, {row['longitude']})</span>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                if pd.notna(row.get("image_name")) and row.get("image_name"):
                    blob = get_report_image(int(row["id"]))
                    if blob:
                        with st.expander(f"View Attached Photo ({row['image_name']})"):
                            st.image(blob, **_stretch_kw())


# ---------------------------------------------------------------------------
# PAGE 9: EMERGENCY MANAGEMENT
# ---------------------------------------------------------------------------
def page_emergency_management() -> None:
    render_hero(
        "Emergency Operations & Preparedness Center",
        "Coordinate high-risk zone monitoring, triage community incident reports, manage verified road closures, and review preparedness guidance.",
    )

    locs_df = get_locations_df()
    reports_df = get_reports_df()
    closures_df = get_road_closures_df()

    high_risk_df = locs_df[locs_df["risk_category"].isin(["High", "Very High"])] if not locs_df.empty else pd.DataFrame()
    pending_reps = reports_df[reports_df["status"] != "Verified"] if not reports_df.empty else pd.DataFrame()
    verified_closures = closures_df[closures_df["status"].str.contains("Closure", na=False)] if not closures_df.empty else pd.DataFrame()

    e1, e2, e3 = st.columns(3)
    with e1:
        render_kpi_card("High / Very High Zones", f"{len(high_risk_df)}", "Priority operational watch", "#DC2626")
    with e2:
        render_kpi_card("Pending Report Triage", f"{len(pending_reps)}", "Awaiting verification", "#CA8A04")
    with e3:
        render_kpi_card("Verified Road Closures", f"{len(verified_closures)}", f"Total road entries: {len(closures_df)}", "#EA580C")

    tab1, tab2, tab3, tab4 = st.tabs([
        "High-Risk Locations",
        "Verify Community Reports",
        "Road Closures & Advisories",
        "Preparedness Recommendations",
    ])

    with tab1:
        if high_risk_df.empty:
            st.success("No High or Very High risk locations currently flagged.")
        else:
            cols = ["location_name", "region", "risk_score", "risk_category", "population_exposed", "rainfall_24h_mm", "primary_driver", "data_source"]
            st.dataframe(high_risk_df[[c for c in cols if c in high_risk_df.columns]], hide_index=True, **_stretch_kw())

    with tab2:
        st.caption("Coordinators can verify pending citizen observations or mark resolved reports.")
        if reports_df.empty:
            st.info("No community reports to triage.")
        else:
            for _, row in reports_df.iterrows():
                c_info, c_act = st.columns([3.5, 1])
                c_info.markdown(
                    f"**#{row['id']} · {row['incident_type']}** at **{row['location_name']}** "
                    f"(`{row['status']}` · Severity: `{row['severity']}`) — {row['description']}"
                )
                if row["status"] != "Verified":
                    if c_act.button("Mark Verified", key=f"ver_{row['id']}", **_stretch_kw()):
                        update_report_status(int(row["id"]), "Verified")
                        st.rerun()
                else:
                    if c_act.button("Revert to Pending", key=f"unver_{row['id']}", **_stretch_kw()):
                        update_report_status(int(row["id"]), "Pending (Unverified)")
                        st.rerun()

    with tab3:
        st.warning("Preloaded closures marked **(Demo)** are sample records for operational demonstration.")
        if not closures_df.empty:
            st.dataframe(
                closures_df[["road_name", "location_name", "status", "reason", "source", "updated_at"]],
                hide_index=True,
                **_stretch_kw(),
            )
        with st.expander("Log New Verified Road Closure or Advisory"):
            with st.form("add_closure_form", clear_on_submit=True):
                rc1, rc2 = st.columns(2)
                road_n = rc1.text_input("Road / Bridge / Underpass Name")
                loc_n = rc2.text_input("Area / City")
                rc3, rc4, rc5 = st.columns(3)
                clat = rc3.number_input("Latitude", value=19.0434, format="%.4f")
                clon = rc4.number_input("Longitude", value=72.8617, format="%.4f")
                cstatus = rc5.selectbox("Status", ["Verified Closure", "Advisory", "Cleared"])
                creason = st.text_input("Reason / Water Condition")
                csource = st.text_input("Reporting Authority / Source", value="Emergency Operations Desk")
                if st.form_submit_button("Save Road Status"):
                    if road_n.strip() and loc_n.strip() and creason.strip():
                        add_road_closure(road_n, loc_n, clat, clon, cstatus, creason, csource)
                        st.success("Road status added.")
                        st.rerun()
                    else:
                        st.error("Road name, area, and reason are required.")

    with tab4:
        p1, p2, p3 = st.columns(3)
        with p1:
            st.markdown(
                """
                #### Before Heavy Rainfall
                - Clear rooftop gutters, courtyard outlets, and local storm drains.
                - Assemble a waterproof 72-hour go-bag (drinking water, torch, power bank, first-aid kit, essential medications, ID copies).
                - Identify elevated assembly points and alternate egress paths away from riverbanks.
                - Move electrical appliances, vehicles, and critical documents above expected water levels.
                """
            )
        with p2:
            st.markdown(
                """
                #### During Flood Watch / Warning
                - **Turn Around, Don't Drown:** Never drive or walk through moving or standing floodwater of unknown depth.
                - Disconnect main electrical breakers if water approaches indoor outlets or ground-floor wiring.
                - Monitor official municipal/meteorological bulletins alongside FloodMind alerts.
                - Stay away from downed power lines, culverts, and saturated embankments.
                """
            )
        with p3:
            st.markdown(
                """
                #### After Water Recedes
                - Wait for official clearance before re-entering flood-affected structures.
                - Inspect foundations, gas lines, and electrical panels before restoring power.
                - Boil or disinfect drinking water until municipal supply safety is confirmed.
                - Document structural damage and report lingering hazards through Community Reporting.
                """
            )


# ---------------------------------------------------------------------------
# PAGE 10: ABOUT FLOODMIND
# ---------------------------------------------------------------------------
def page_about() -> None:
    render_hero(
        "About FloodMind",
        "Architecture, transparent AI/risk methodology, limitations, and deployment overview.",
    )

    col_intro, col_logo = st.columns([3, 1])
    with col_intro:
        st.markdown(
            """
            ### Project Objective
            **FloodMind** is an open, deployment-ready hyperlocal flood prediction and disaster intelligence platform
            built with Python and Streamlit. It integrates rainfall monitoring, terrain vulnerability assessment,
            interactive geospatial visualization, aerial/satellite image water screening, threshold alerting, and
            community reporting into a single unified dashboard that runs **without paid AI API keys**.

            ### Problem Statement
            Flooding is one of the most frequent and damaging natural hazards globally, yet small municipalities,
            campuses, and community responders often lack affordable, unified tools that connect weather forecasts,
            local drainage/elevation context, citizen observations, and transparent risk explanations in one place.
            """
        )
    with col_logo:
        if LOGO_PATH.exists():
            st.image(str(LOGO_PATH), width=170)

    st.markdown("---")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown(
            """
            ### Technology Stack
            - **Application Framework:** Streamlit (single-process deployment on Streamlit Community Cloud)
            - **Hydro-Risk & ML Analytics:** NumPy, Pandas, Scikit-learn
            - **Geospatial & Charts:** Folium, `streamlit-folium`, Plotly
            - **Computer Vision / Raster:** OpenCV (`opencv-python-headless`), Pillow, `tifffile`
            - **Live Weather & Geocoding:** Open-Meteo Public APIs (no API key required)
            - **Database:** Built-in Python SQLite (`sqlite3`) with automatic sample seeding
            """
        )
    with c2:
        st.markdown(
            """
            ### Transparent AI & Risk Methodology
            FloodMind computes a `0–100` flood-risk score using an explicit, inspectable weighted model:
            1. **Rainfall Intensity (24h & 72h):** `32%`
            2. **Elevation & Terrain Slope Vulnerability:** `20%`
            3. **River & Waterbody Proximity:** `18%`
            4. **Drainage Capacity Deficit:** `16%`
            5. **Soil Saturation & 5-Year Flood History:** `14%`

            Every prediction reports **Data Availability %**, **Missing Defaults Used**, and a **Heuristic vs. Experimental Demo Fit** disclosure.
            """
        )

    st.markdown("---")
    st.markdown(
        """
        ### Limitations & Future Improvements
        - **Current Limitations:**
          - Without locally calibrated historical flood-claim ground truth, risk scores are heuristic estimates rather than validated hydrological simulations.
          - Baseline stations, alerts, and initial closures are clearly labelled **DEMO DATA**.
          - Ordinary RGB satellite/drone photos lack Near-Infrared (NIR) bands and produce approximate visual segmentation rather than true spectral NDWI.
          - Route analysis screens proximity to known hazard zones and does not guarantee safe passage.
          - Alerts operate inside the Streamlit console only (no SMS/email gateway configured).
        - **Planned Improvements:**
          - Integration with gauge-calibrated hydrodynamic models and regional DEM elevation APIs.
          - Sentinel-1 SAR cloud-penetrating flood extent ingestion.
          - Multi-user role authentication and persistent external PostgreSQL/PostGIS storage for long-term cloud deployments.
        """
    )


# ---------------------------------------------------------------------------
# MAIN APPLICATION SHELL & SIDEBAR NAVIGATION
# ---------------------------------------------------------------------------
def main() -> None:
    st.set_page_config(
        page_title="FloodMind | AI Disaster Intelligence",
        page_icon="🌊",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    inject_custom_css()
    init_db()

    with st.sidebar:
        if LOGO_PATH.exists():
            c_l, c_t = st.columns([1, 2.4])
            with c_l:
                st.image(str(LOGO_PATH), width=58)
            with c_t:
                st.markdown("### FloodMind")
                st.caption("Disaster Intelligence")
        else:
            st.markdown("### 🌊 FloodMind")
            st.caption("Hyperlocal Flood Intelligence")

        st.markdown("---")
        pages = [
            "Home Dashboard",
            "AI Flood Prediction",
            "Interactive Flood Risk Map",
            "Weather & Rainfall Monitoring",
            "Safe Route Analysis",
            "Satellite Image Analysis",
            "Early Warning System",
            "Community Flood Reporting",
            "Emergency Management",
            "About FloodMind",
        ]
        selected_page = st.radio("Navigation", pages, label_visibility="collapsed")

        st.markdown("---")
        st.markdown(
            """
            <div style="font-size:0.78rem;line-height:1.45;color:#CBD5E1;">
                <strong>Runtime Status</strong><br>
                • Engine: Local Python + NumPy<br>
                • External AI Key: <b>Not Required</b><br>
                • Weather: Open-Meteo (Public)<br>
                • Storage: Local SQLite + Sample CSV
            </div>
            """,
            unsafe_allow_html=True,
        )

    dispatch = {
        "Home Dashboard": page_home_dashboard,
        "AI Flood Prediction": page_ai_flood_prediction,
        "Interactive Flood Risk Map": page_interactive_map,
        "Weather & Rainfall Monitoring": page_weather_monitoring,
        "Safe Route Analysis": page_route_analysis,
        "Satellite Image Analysis": page_satellite_analysis,
        "Early Warning System": page_early_warning,
        "Community Flood Reporting": page_community_reporting,
        "Emergency Management": page_emergency_management,
        "About FloodMind": page_about,
    }
    dispatch[selected_page]()


if __name__ == "__main__":
    main()
