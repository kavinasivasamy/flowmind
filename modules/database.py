"""
SQLite Persistence and Sample Dataset Loader for FloodMind.

Uses relative paths rooted at the project directory and automatically falls back
to a temporary writable directory if the project data directory is read-only.
"""

from __future__ import annotations

import os
import sqlite3
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional

import pandas as pd

from modules.prediction import categorize_risk, score_dataframe

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
SAMPLE_CSV_PATH = DATA_DIR / "sample_flood_data.csv"


def _resolve_db_path() -> Path:
    """Pick a writable SQLite database path (project data/ first, temp dir fallback)."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    candidate = DATA_DIR / "floodmind.db"
    try:
        with open(candidate, "a", encoding="utf-8"):
            pass
        return candidate
    except OSError:
        return Path(tempfile.gettempdir()) / "floodmind.db"


DB_PATH = _resolve_db_path()


def _get_connection() -> sqlite3.Connection:
    conn = sqlite3.connect(str(DB_PATH), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    """Create tables if missing and seed initial demo data once."""
    with _get_connection() as conn:
        cur = conn.cursor()

        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS analyzed_locations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                location_id TEXT,
                location_name TEXT NOT NULL,
                region TEXT,
                latitude REAL,
                longitude REAL,
                rainfall_24h_mm REAL,
                rainfall_72h_mm REAL,
                elevation_m REAL,
                slope_deg REAL,
                river_distance_km REAL,
                drainage_score REAL,
                soil_moisture_pct REAL,
                historical_floods_5yr INTEGER,
                population_exposed INTEGER,
                risk_score REAL,
                risk_category TEXT,
                confidence_label TEXT,
                primary_driver TEXT,
                data_source TEXT,
                is_demo INTEGER DEFAULT 0,
                last_updated TEXT
            )
            """
        )

        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS alerts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                alert_code TEXT,
                alert_type TEXT NOT NULL,
                location_name TEXT NOT NULL,
                risk_level TEXT NOT NULL,
                risk_score REAL,
                reason TEXT NOT NULL,
                recommended_action TEXT NOT NULL,
                status TEXT DEFAULT 'Active',
                is_demo INTEGER DEFAULT 0,
                created_at TEXT
            )
            """
        )

        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS community_reports (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                location_name TEXT NOT NULL,
                latitude REAL,
                longitude REAL,
                incident_type TEXT NOT NULL,
                severity TEXT NOT NULL,
                description TEXT NOT NULL,
                status TEXT DEFAULT 'Pending (Unverified)',
                image_name TEXT,
                image_bytes BLOB,
                is_demo INTEGER DEFAULT 0,
                created_at TEXT
            )
            """
        )

        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS road_closures (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                road_name TEXT NOT NULL,
                location_name TEXT NOT NULL,
                latitude REAL,
                longitude REAL,
                status TEXT NOT NULL,
                reason TEXT NOT NULL,
                source TEXT NOT NULL,
                is_demo INTEGER DEFAULT 0,
                updated_at TEXT
            )
            """
        )
        conn.commit()

    _seed_if_empty()


def load_sample_csv() -> pd.DataFrame:
    """Load and score the baseline sample CSV safely."""
    if not SAMPLE_CSV_PATH.exists():
        return pd.DataFrame()
    df = pd.read_csv(SAMPLE_CSV_PATH)
    return score_dataframe(df)


def _seed_if_empty() -> None:
    """Populate initial demo locations, alerts, reports, and road closures if tables are empty."""
    with _get_connection() as conn:
        cur = conn.cursor()

        loc_count = cur.execute("SELECT COUNT(*) FROM analyzed_locations").fetchone()[0]
        if loc_count == 0:
            sample_df = load_sample_csv()
            if not sample_df.empty:
                for _, row in sample_df.iterrows():
                    cur.execute(
                        """
                        INSERT INTO analyzed_locations (
                            location_id, location_name, region, latitude, longitude,
                            rainfall_24h_mm, rainfall_72h_mm, elevation_m, slope_deg,
                            river_distance_km, drainage_score, soil_moisture_pct,
                            historical_floods_5yr, population_exposed, risk_score,
                            risk_category, confidence_label, primary_driver,
                            data_source, is_demo, last_updated
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            row.get("location_id"),
                            row.get("location_name"),
                            row.get("region"),
                            row.get("latitude"),
                            row.get("longitude"),
                            row.get("rainfall_24h_mm"),
                            row.get("rainfall_72h_mm"),
                            row.get("elevation_m"),
                            row.get("slope_deg"),
                            row.get("river_distance_km"),
                            row.get("drainage_score"),
                            row.get("soil_moisture_pct"),
                            int(row.get("historical_floods_5yr", 0)),
                            int(row.get("population_exposed", 0)),
                            float(row.get("risk_score", 0.0)),
                            row.get("risk_category"),
                            row.get("confidence_label"),
                            row.get("primary_driver"),
                            "DEMO_SAMPLE",
                            1,
                            str(row.get("last_updated", datetime.now().strftime("%Y-%m-%d %H:%M"))),
                        ),
                    )

        alert_count = cur.execute("SELECT COUNT(*) FROM alerts").fetchone()[0]
        if alert_count == 0:
            demo_alerts = [
                (
                    "ALT-101",
                    "Flash Flood Warning (Demo)",
                    "Kaziranga - Floodplain Sector",
                    "Very High",
                    88.4,
                    "Demo threshold exceeded: 210 mm / 24h rainfall, 0.4 km river proximity, poor drainage.",
                    "Avoid low-lying floodplain access roads and monitor official Assam disaster bulletins.",
                    "Active",
                    1,
                    "2026-12-01 08:15",
                ),
                (
                    "ALT-102",
                    "River Overflow Watch (Demo)",
                    "Guwahati - Brahmaputra Corridor",
                    "Very High",
                    82.7,
                    "Demo threshold exceeded: 195 mm / 24h rainfall and 89% soil saturation near river.",
                    "Prepare emergency supplies, avoid riverbank embankments, and check traffic diversions.",
                    "Active",
                    1,
                    "2026-12-01 08:20",
                ),
                (
                    "ALT-103",
                    "Urban Waterlogging Warning (Demo)",
                    "Mumbai - Sion & Hindmata",
                    "Very High",
                    77.9,
                    "Demo threshold exceeded: 168 mm / 24h rainfall with low elevation (4.5 m) and drainage deficit.",
                    "Avoid submerged railway underpasses and use elevated arterial routes where verified open.",
                    "Active",
                    1,
                    "2026-12-01 08:25",
                ),
                (
                    "ALT-104",
                    "Estuarine Flood Watch (Demo)",
                    "Kochi - Periyar Estuarine Zone",
                    "High",
                    72.3,
                    "High rainfall (154 mm / 24h) combined with coastal elevation (3.2 m).",
                    "Monitor tidal surge schedules and keep essential documents elevated.",
                    "Active",
                    1,
                    "2026-12-01 08:30",
                ),
            ]
            cur.executemany(
                """
                INSERT INTO alerts (
                    alert_code, alert_type, location_name, risk_level, risk_score,
                    reason, recommended_action, status, is_demo, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                demo_alerts,
            )

        report_count = cur.execute("SELECT COUNT(*) FROM community_reports").fetchone()[0]
        if report_count == 0:
            demo_reports = [
                (
                    "Mumbai - Sion & Hindmata",
                    19.0434,
                    72.8617,
                    "Road Submergence",
                    "High",
                    "[DEMO REPORT] Knee-deep water pooling reported near Sion Circle underpass following heavy morning rain.",
                    "Verified",
                    None,
                    None,
                    1,
                    "2026-12-01 09:05",
                ),
                (
                    "Patna - Ganga Basin East",
                    25.5941,
                    85.1376,
                    "Embankment Seepage",
                    "Very High",
                    "[DEMO REPORT] Water overflowing local drainage culvert near riverbank approach road.",
                    "Verified",
                    None,
                    None,
                    1,
                    "2026-12-01 09:30",
                ),
                (
                    "Chennai - Velachery Lowland",
                    12.9815,
                    80.2180,
                    "Blocked Storm Drain",
                    "Moderate",
                    "[DEMO REPORT] Citizen observation of clogged storm drain causing curb overflow on residential street.",
                    "Pending (Unverified)",
                    None,
                    None,
                    1,
                    "2026-12-01 10:15",
                ),
            ]
            cur.executemany(
                """
                INSERT INTO community_reports (
                    location_name, latitude, longitude, incident_type, severity,
                    description, status, image_name, image_bytes, is_demo, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                demo_reports,
            )

        road_count = cur.execute("SELECT COUNT(*) FROM road_closures").fetchone()[0]
        if road_count == 0:
            demo_closures = [
                (
                    "NH-37 Kaziranga Lowland Stretch",
                    "Kaziranga - Floodplain Sector",
                    26.5775,
                    93.1711,
                    "Verified Closure (Demo)",
                    "Overtopping floodwater across low-lying highway segments.",
                    "Demo Traffic Control Feed",
                    1,
                    "2026-12-01 08:40",
                ),
                (
                    "AT Road Riverfront Underpass",
                    "Guwahati - Brahmaputra Corridor",
                    26.1445,
                    91.7362,
                    "Verified Closure (Demo)",
                    "Severe waterlogging and drainage backflow.",
                    "Demo Municipal Emergency Log",
                    1,
                    "2026-12-01 08:50",
                ),
                (
                    "Ganga Driveway East Access",
                    "Patna - Ganga Basin East",
                    25.5941,
                    85.1376,
                    "Verified Closure (Demo)",
                    "Riverbank surge advisory and submerged approach lane.",
                    "Demo District Disaster Cell",
                    1,
                    "2026-12-01 09:10",
                ),
                (
                    "Hindmata Flyover Service Lane",
                    "Mumbai - Sion & Hindmata",
                    19.0434,
                    72.8617,
                    "Advisory (Demo)",
                    "Slow-moving traffic due to localized surface water accumulation.",
                    "Demo Civic Traffic Update",
                    1,
                    "2026-12-01 09:20",
                ),
            ]
            cur.executemany(
                """
                INSERT INTO road_closures (
                    road_name, location_name, latitude, longitude, status,
                    reason, source, is_demo, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                demo_closures,
            )

        conn.commit()


def get_locations_df() -> pd.DataFrame:
    """Return all analyzed & sample locations as a DataFrame."""
    init_db()
    with _get_connection() as conn:
        df = pd.read_sql_query("SELECT * FROM analyzed_locations ORDER BY risk_score DESC", conn)
    return df


def save_prediction(
    location_name: str,
    region: str,
    latitude: Optional[float],
    longitude: Optional[float],
    prediction_result: Dict[str, Any],
    population_exposed: int = 0,
    data_source: str = "USER_ANALYSIS",
) -> None:
    """Persist a user-run flood-risk analysis into the local SQLite database."""
    init_db()
    inputs = prediction_result["resolved_inputs"]
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M")
    loc_code = f"USR-{datetime.now().strftime('%H%M%S')}"
    primary_driver = (
        prediction_result["summary_reasons"][0]
        if prediction_result.get("summary_reasons")
        else ""
    )

    with _get_connection() as conn:
        conn.execute(
            """
            INSERT INTO analyzed_locations (
                location_id, location_name, region, latitude, longitude,
                rainfall_24h_mm, rainfall_72h_mm, elevation_m, slope_deg,
                river_distance_km, drainage_score, soil_moisture_pct,
                historical_floods_5yr, population_exposed, risk_score,
                risk_category, confidence_label, primary_driver,
                data_source, is_demo, last_updated
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                loc_code,
                location_name.strip() or "Custom Location",
                region.strip() or "Custom Region",
                latitude,
                longitude,
                inputs["rainfall_24h_mm"],
                inputs["rainfall_72h_mm"],
                inputs["elevation_m"],
                inputs["slope_deg"],
                inputs["river_distance_km"],
                inputs["drainage_score"],
                inputs["soil_moisture_pct"],
                inputs["historical_floods_5yr"],
                int(population_exposed),
                float(prediction_result["risk_score"]),
                prediction_result["risk_category"],
                prediction_result["confidence_label"],
                primary_driver,
                data_source,
                0,
                now_str,
            ),
        )
        conn.commit()


def get_alerts_df() -> pd.DataFrame:
    init_db()
    with _get_connection() as conn:
        return pd.read_sql_query("SELECT * FROM alerts ORDER BY id DESC", conn)


def create_alert(
    alert_type: str,
    location_name: str,
    risk_level: str,
    risk_score: float,
    reason: str,
    recommended_action: str,
    is_demo: int = 0,
) -> None:
    init_db()
    code = f"ALT-{datetime.now().strftime('%m%d%H%M%S')}"
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M")
    with _get_connection() as conn:
        conn.execute(
            """
            INSERT INTO alerts (
                alert_code, alert_type, location_name, risk_level, risk_score,
                reason, recommended_action, status, is_demo, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, 'Active', ?, ?)
            """,
            (
                code,
                alert_type,
                location_name,
                risk_level,
                float(risk_score),
                reason,
                recommended_action,
                is_demo,
                now_str,
            ),
        )
        conn.commit()


def update_alert_status(alert_id: int, new_status: str) -> None:
    init_db()
    with _get_connection() as conn:
        conn.execute("UPDATE alerts SET status = ? WHERE id = ?", (new_status, int(alert_id)))
        conn.commit()


def get_reports_df(include_blobs: bool = False) -> pd.DataFrame:
    init_db()
    cols = (
        "id, location_name, latitude, longitude, incident_type, severity, "
        "description, status, image_name, is_demo, created_at"
    )
    if include_blobs:
        cols += ", image_bytes"
    with _get_connection() as conn:
        return pd.read_sql_query(f"SELECT {cols} FROM community_reports ORDER BY id DESC", conn)


def get_report_image(report_id: int) -> Optional[bytes]:
    init_db()
    with _get_connection() as conn:
        row = conn.execute(
            "SELECT image_bytes FROM community_reports WHERE id = ?", (int(report_id),)
        ).fetchone()
    if row and row["image_bytes"]:
        return bytes(row["image_bytes"])
    return None


def submit_report(
    location_name: str,
    latitude: Optional[float],
    longitude: Optional[float],
    incident_type: str,
    severity: str,
    description: str,
    image_name: Optional[str] = None,
    image_bytes: Optional[bytes] = None,
) -> None:
    init_db()
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M")
    with _get_connection() as conn:
        conn.execute(
            """
            INSERT INTO community_reports (
                location_name, latitude, longitude, incident_type, severity,
                description, status, image_name, image_bytes, is_demo, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, 'Pending (Unverified)', ?, ?, 0, ?)
            """,
            (
                location_name.strip(),
                latitude,
                longitude,
                incident_type,
                severity,
                description.strip(),
                image_name,
                image_bytes,
                now_str,
            ),
        )
        conn.commit()


def update_report_status(report_id: int, new_status: str) -> None:
    init_db()
    with _get_connection() as conn:
        conn.execute(
            "UPDATE community_reports SET status = ? WHERE id = ?",
            (new_status, int(report_id)),
        )
        conn.commit()


def get_road_closures_df() -> pd.DataFrame:
    init_db()
    with _get_connection() as conn:
        return pd.read_sql_query("SELECT * FROM road_closures ORDER BY id DESC", conn)


def add_road_closure(
    road_name: str,
    location_name: str,
    latitude: Optional[float],
    longitude: Optional[float],
    status: str,
    reason: str,
    source: str = "Emergency Operations Desk",
) -> None:
    init_db()
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M")
    with _get_connection() as conn:
        conn.execute(
            """
            INSERT INTO road_closures (
                road_name, location_name, latitude, longitude, status,
                reason, source, is_demo, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, 0, ?)
            """,
            (
                road_name.strip(),
                location_name.strip(),
                latitude,
                longitude,
                status,
                reason.strip(),
                source.strip(),
                now_str,
            ),
        )
        conn.commit()
