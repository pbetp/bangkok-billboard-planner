# Bangkok Digital Billboard Planner

2190513 Data Science (ICE) · Project 2026/1 · Bangkok CCTV Image Analysis

**Question:** If we install digital billboards at some of the 100 BMA CCTV locations, **where** should they go and **which hours (06:00–21:00)** should be sold at a premium, and to which audience?

Pipeline: raw CCTV frames → YOLO vehicle/person counts → cleaning → camera × hour table → + scraped context (weather, PM2.5, OSM places, transit, holidays) → exposure score, ranking, clustering, planner → Streamlit dashboard.

**เริ่มที่นี่ → [TASKS.md](TASKS.md)** (แบ่งงาน 4 คน + วิธี clone / pull / push)

## Quick start
```bash
pip install -r requirements.txt
python main.py            # fake data (if no real data yet) -> clean -> scrape -> analysis
python main.py dashboard  # open the Streamlit dashboard
```
Step 1 (YOLO counting) runs on Google Colab: `notebooks/1_raw_yolo_count.ipynb`.

## Structure
```
main.py                            # runs every step (python main.py <step>)
notebooks/1_raw_yolo_count.ipynb   # Person 1 – Colab: YOLO counts + image quality per frame
scripts/clean.py                   # Person 2 – cleaning, camera-hour table, average over days
scripts/scrape.py                  # Person 2 – 4 external sources (separate task in the brief)
scripts/analysis.py                # Person 3 – exposure score, ranking, stability, clusters, planner
app/dashboard.py                   # Person 4 – Streamlit
scripts/fake_data.py               # fake raw data so everyone can start now
data/raw/        data/external/        data/processed/        docs/
```

## Data contracts (keep these column names!)
**data/raw/frame_counts.csv** (from step1 notebook): `path, camera, file, timestamp, read_error, brightness, contrast, sharpness, ahash, h, w, n_person, n_bicycle, n_car, n_motorcycle, n_bus, n_truck, mean_conf`

**data/processed/cameras.csv**: `camera, name, lat, lon`

**data/processed/hourly.csv** (one row per camera × date × hour, clean frames only):
`camera, date, hour, is_weekend, n_frames, car, motorcycle, bus, truck, person, vehicles, brightness`
(counts = average per frame in that hour)

**data/processed/hourly_avg.csv** (averaged over all days): `camera, is_weekend, hour, car, motorcycle, bus, truck, person, vehicles`

**data/external/weather_hourly.csv**: `camera, time, rain_mm, temp_c, cloud_pct`
**data/external/air_hourly.csv**: `camera, time, pm25`
**data/external/camera_context.csv**: `camera, n_mall, n_office, n_school, n_food, n_station, n_bus_stop, nearest_station_m`
**data/external/holidays.csv**: `date, name`

**data/processed/scores.csv** (from 03): `camera, date, hour, is_weekend, exposure, ...`

## Team
1. … – raw data (YOLO)
2. … – cleaning + web scraping
3. … – data analysis
4. … – dashboard + presentation

## Gen-AI usage
See `docs/AI_USAGE.md`.
