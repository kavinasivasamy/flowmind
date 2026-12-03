# FloodMind — Hyperlocal Flood Prediction & AI-Powered Disaster Intelligence System

FloodMind is a complete, Streamlit Community Cloud–ready disaster intelligence dashboard built in Python. It combines transparent local flood-risk scoring, live Open-Meteo weather integration (with offline sample fallback), interactive Folium hazard mapping, corridor safety screening, OpenCV/NumPy satellite & aerial water-region analysis, threshold-based early warnings, community incident reporting, and emergency management workflows — **with zero external AI API keys required**.

---

## Key Features

1. **Home Dashboard**
   - Total monitored & user-analyzed locations, high/very-high risk counts, rainfall summary, active alerts, and interactive Plotly risk distribution charts.
2. **AI Flood Prediction (Local, No API Key)**
   - Enter or select a location and supply rainfall (24h/72h), elevation, terrain slope, river distance, drainage score, soil moisture, and historical flood frequency.
   - Computes a transparent `0–100` flood-risk score categorized into **Low**, **Moderate**, **High**, and **Very High** with factor-by-factor contributions and plain-English explanations.
   - Displays input completeness / data-quality indicators and clearly distinguishes the **heuristic weighted-risk engine** from an optional **experimental scikit-learn demo fit on sample data**.
3. **Interactive Flood Risk Map**
   - Folium + `streamlit-folium` interactive map with risk-colored markers, radius zones, optional risk heatmap, verified road closures, and community report overlays.
   - Clearly labels baseline sample monitoring points as **DEMO DATA** and handles empty or invalid coordinates gracefully.
4. **Weather & Rainfall Monitoring**
   - Uses **Open-Meteo** public Geocoding and Forecast APIs (no API key required) for live temperature, humidity, wind, pressure, 72-hour hourly precipitation, and 5-day forecasts.
   - Automatically falls back to clearly labelled **SAMPLE FALLBACK DATA** if offline or unreachable.
5. **Safe Route Analysis**
   - Evaluates FloodMind risk zones, verified road closures, and community reports near a travel corridor between Start and Destination coordinates.
   - Optionally uses public OSRM road geometry when reachable; when offline/unavailable, explains the routing limitation instead of generating fake street routes, and never claims a route is guaranteed safe.
6. **Satellite Image Analysis**
   - Upload PNG, JPG, JPEG, or GeoTIFF imagery (plus a 1-click built-in synthetic demo scene).
   - Ordinary RGB imagery runs OpenCV/NumPy visual water-region segmentation, explicitly labelled as **Approximate Visual Analysis**.
   - Multispectral GeoTIFF imagery with Green + NIR bands computes true **NDWI = (Green - NIR) / (Green + NIR)**.
7. **Early Warning System**
   - Configurable risk-threshold alert generator showing alert type, location, risk level, reason, recommended action, and acknowledgement controls inside Streamlit (explicitly in-app only; no SMS/email claimed).
8. **Community Flood Reporting**
   - Citizen incident submission form (location, coordinates, incident type, severity, description, optional image upload) stored in local SQLite with **Pending (Unverified)** vs **Verified** workflow.
9. **Emergency Management**
   - Operational overview of high-risk zones, unverified vs verified community reports, verified road closures (with closure logging), and flood preparedness checklists.
10. **About FloodMind**
    - Project objective, problem statement, technology stack, transparent methodology, limitations, and roadmap.

---

## Technology Stack

- **Frontend / App Framework:** Streamlit
- **Data & Analytics:** Pandas, NumPy, Scikit-learn
- **Visualization:** Plotly, Folium, `streamlit-folium`
- **Image & Raster Processing:** OpenCV (`opencv-python-headless`), Pillow, `tifffile`
- **Weather & Geocoding API:** Open-Meteo Public API (no key required)
- **Persistence:** Python built-in SQLite (`sqlite3`)

---

## Project Folder Structure

```text
FloodMind/
│
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
│
├── modules/
│   ├── __init__.py
│   ├── prediction.py
│   ├── weather.py
│   ├── flood_map.py
│   ├── satellite.py
│   ├── route_analysis.py
│   ├── alerts.py
│   └── database.py
│
├── assets/
│   └── logo.png
│
└── data/
    └── sample_flood_data.csv
```

---

## Local Installation & Running

1. **Clone the repository:**
   ```bash
   git clone https://github.com/<your-username>/FloodMind.git
   cd FloodMind
   ```

2. **Create and activate a virtual environment (recommended):**
   ```bash
   python -m venv .venv
   # Windows PowerShell:
   .venv\Scripts\Activate.ps1
   # macOS / Linux:
   source .venv/bin/activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Run the application:**
   ```bash
   streamlit run app.py
   ```

---

## Uploading to GitHub

1. Initialize Git (if not already initialized) and commit all project files:
   ```bash
   git init
   git add .
   git commit -m "Initial FloodMind Streamlit application"
   ```
2. Create a new repository on GitHub (e.g., `FloodMind`).
3. Push your local repository:
   ```bash
   git branch -M main
   git remote add origin https://github.com/<your-username>/FloodMind.git
   git push -u origin main
   ```

---

## Deploying to Streamlit Community Cloud

1. Push your `FloodMind` repository to GitHub with `app.py` and `requirements.txt` in the root directory.
2. Sign in to [Streamlit Community Cloud](https://share.streamlit.io/) with your GitHub account.
3. Click **New app**.
4. Select:
   - **Repository:** `<your-username>/FloodMind`
   - **Branch:** `main`
   - **Main file path:** `app.py`
5. Click **Deploy!** (No secrets or API keys are required.)

---

## Known Limitations & Safety Disclaimers

- **Heuristic Risk Scoring:** Without a region-specific, ground-truth-calibrated hydrological dataset, FloodMind uses a transparent weighted-risk formula. Experimental `scikit-learn` comparisons are trained only on the baseline sample CSV and are not validated operational forecasts.
- **Demo Baseline Data:** Preloaded locations, sample alerts, and sample road closures are clearly marked as **DEMO DATA** for demonstration.
- **No Guaranteed Safe Routing:** Road flood conditions change rapidly. Corridor screening only checks proximity to known monitored risk zones and reported closures.
- **RGB vs. Spectral Satellite Analysis:** Ordinary RGB photos lack Near-Infrared (NIR) bands; visual water segmentation is approximate and cannot replace multispectral NDWI or SAR flood mapping.
- **In-App Alerts Only:** Alerts are displayed within the Streamlit UI; SMS, email, and push notifications are not configured.
- **Ephemeral Cloud Storage:** On Streamlit Community Cloud, local SQLite writes persist during active container sessions but reset when the container restarts or redeploys.
