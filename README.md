# Bangkok Digital Billboard Planner

2190513 Data Science (ICE) · Project 2026/1 · Bangkok CCTV Image Analysis

**Live dashboard: https://bangkok-billboard-planner.streamlit.app**

If we install digital billboards at some of the 100 BMA CCTV locations, where should they go, which hours (06:00–21:00) should be sold at a premium, and to which audience?

Pipeline: raw CCTV frames → YOLO vehicle/person counts → cleaning → camera × hour table → + scraped context (weather, PM2.5, OSM places, transit, holidays) → exposure score, ranking, clustering, planner → Streamlit dashboard.

## Quick start
```bash
pip install -r requirements.txt
python main.py            # clean -> scrape -> analysis (on the real data in data/raw/)
python main.py dashboard  # open the Streamlit dashboard
```
Step 1 (YOLO counting) is already done. `python scripts/yolo_count.py --run` wrote `data/raw/frame_counts.csv`
on a local GPU in 13 minutes (RTX 4060). `notebooks/1_raw_yolo_count.ipynb` does the same on Colab if you have no GPU.

## Structure
```
main.py                            # runs every step (python main.py <step>)
scripts/yolo_count.py              # YOLO counts + image quality per frame (local GPU)
notebooks/1_raw_yolo_count.ipynb   # same on Colab (fallback)
scripts/manual_sample.py, yolo_accuracy.py  # YOLO vs hand counts (docs/yolo_accuracy.md)
scripts/qa_images.py               # picture sheets for the cleaning thresholds (docs/qa/)
scripts/clean.py                   # cleaning, camera-hour table, average over days
scripts/scrape.py                  # external sources, see docs/sources.md
scripts/analysis.py                # exposure score, ranking, stability, clusters, planner
app/dashboard.py                   # Streamlit
data/raw/        data/external/        data/processed/        docs/
```

## Data contracts
Columns marked "added" were not in the original plan.

- `data/raw/frame_counts.csv` (from `scripts/yolo_count.py`): `path, camera, file, timestamp, read_error, brightness, contrast, sharpness, ahash, h, w, n_person, n_bicycle, n_car, n_motorcycle, n_bus, n_truck, mean_conf`, added `n_pedestrian` (persons minus motorcycle/bicycle riders) and `dhash` (256-bit image fingerprint)
- `data/processed/cameras.csv`: `camera, name, lat, lon`, added `name_th, direction`
- `data/processed/hourly.csv`, one row per camera × date × hour, clean frames only: `camera, date, hour, is_weekend, n_frames, car, motorcycle, bus, truck, person, vehicles, brightness`, added `pedestrian`. Counts are the average per frame in that hour.
- `data/processed/hourly_avg.csv`, averaged over all days: `camera, is_weekend, hour, car, motorcycle, bus, truck, person, vehicles`, added `pedestrian`
- `data/external/weather_hourly.csv`: `camera, time, rain_mm, temp_c, cloud_pct`
- `data/external/air_hourly.csv`: `camera, time, pm25`
- `data/external/camera_context.csv`: `camera, n_mall, n_office, n_school, n_food, n_station, n_bus_stop, nearest_station_m`, added `n_billboard`
- `data/external/holidays.csv`: `date, name`, plus `name_th` (scraped from Wikipedia)
- `data/processed/scores.csv` (from the analysis step): `camera, date, hour, is_weekend, exposure, ...`

Other files: `quality_report.csv` (frames removed per cleaning rule), `coverage.csv` (images per camera per day),
`manual_count.csv` and `yolo_accuracy.csv` (YOLO vs hand counts), `data/samples/<camera>.jpg` (one image per camera with YOLO boxes).

## Team
Group Doomsday. Who did what: [TASKS.md](TASKS.md).

## Gen-AI usage
See `docs/AI_USAGE.md`.
