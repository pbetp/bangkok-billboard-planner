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
Step 1 (YOLO counting) is done: `python scripts/yolo_count.py --run` on a local GPU wrote `data/raw/frame_counts.csv`
(13 min on an RTX 4060). `notebooks/1_raw_yolo_count.ipynb` (Colab) is the fallback.

## Structure
```
main.py                            # runs every step (python main.py <step>)
scripts/yolo_count.py              # Person 1 – YOLO counts + image quality per frame (local GPU)
notebooks/1_raw_yolo_count.ipynb   # Person 1 – same on Colab (fallback)
scripts/manual_sample.py, yolo_accuracy.py  # Person 1 – YOLO vs hand counts (docs/yolo_accuracy.md)
scripts/qa_images.py               # Person 2 – picture sheets for the cleaning thresholds (docs/qa/)
scripts/clean.py                   # Person 2 – cleaning, camera-hour table, average over days
scripts/scrape.py                  # Person 2 – external sources, see docs/sources.md
scripts/analysis.py                # Person 3 – exposure score, ranking, stability, clusters, planner
app/dashboard.py                   # Person 4 – Streamlit
scripts/fake_data.py               # fake raw data so everyone can start now
data/raw/        data/external/        data/processed/        docs/
```

## Data contracts (keep these column names!)
**data/raw/frame_counts.csv** (from scripts/yolo_count.py): `path, camera, file, timestamp, read_error, brightness, contrast, sharpness, ahash, h, w, n_person, n_bicycle, n_car, n_motorcycle, n_bus, n_truck, mean_conf` + added `n_pedestrian` (persons minus motorcycle/bicycle riders), `dhash` (256-bit image fingerprint)

**data/processed/cameras.csv**: `camera, name, lat, lon` + added `name_th, direction`

**data/processed/hourly.csv** (one row per camera × date × hour, clean frames only):
`camera, date, hour, is_weekend, n_frames, car, motorcycle, bus, truck, person, vehicles, brightness` + added `pedestrian`
(counts = average per frame in that hour)

**data/processed/hourly_avg.csv** (averaged over all days): `camera, is_weekend, hour, car, motorcycle, bus, truck, person, vehicles` + added `pedestrian`

Also: `quality_report.csv` (frames removed per cleaning rule), `coverage.csv` (images per camera per day),
`manual_count.csv` + `yolo_accuracy.csv` (YOLO vs hand counts), `data/samples/<camera>.jpg` (one image with YOLO boxes per camera)

**data/external/weather_hourly.csv**: `camera, time, rain_mm, temp_c, cloud_pct`
**data/external/air_hourly.csv**: `camera, time, pm25`
**data/external/camera_context.csv**: `camera, n_mall, n_office, n_school, n_food, n_station, n_bus_stop, nearest_station_m` + added `n_billboard`
**data/external/holidays.csv**: `date, name` (+ `name_th`; scraped from Wikipedia)

**data/processed/scores.csv** (from 03): `camera, date, hour, is_weekend, exposure, ...`

## Team
1. … – raw data (YOLO)
2. … – cleaning + web scraping
3. … – data analysis
4. … – dashboard + presentation

## Gen-AI usage
See `docs/AI_USAGE.md`.
