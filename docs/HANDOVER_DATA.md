# Data handover: raw data, cleaning, scraping → analysis

From Person 1 + 2 (YOLO, cleaning, web scraping) to Person 3 (analysis). Written Mon 7 Dec 2026.
Everything below is in the repo: `git pull`, then `python main.py analysis` runs on the **real** data
(no fake data needed any more).

---

## 1. TL;DR
- **100 cameras, 61,319 images**, Tue 25 – Mon 31 Aug 2026 (5 weekdays + Sat/Sun), 06:00–21:00, one image about every 10 min.
- Every image was counted with **YOLO (yolo11l)**; 1.9% of images were removed by cleaning; 60,144 usable.
- Main table for you: **`data/processed/hourly.csv`** (camera × date × hour, 10,578 rows) and
  **`hourly_avg.csv`** (camera × weekday/weekend × hour, 3,165 rows).
- External data, joined per camera: weather + PM2.5 (hourly), places within 500 m (OpenStreetMap), holidays.
- **Most important caveat:** YOLO finds cars well (~103% of a human count) but only **~28% of motorcycles**
  (multiply by ~3.5) and calls many vans "truck". Details in section 5.

## 2. Files (all in the repo)

| File | One row per | Columns (bold = added by us, not in the original README contract) |
|---|---|---|
| `data/processed/cameras.csv` | camera (100) | `camera, name, lat, lon,` **`name_th, direction`** |
| `data/processed/hourly.csv` | camera × date × hour | `camera, date, hour, is_weekend, n_frames, car, motorcycle, bus, truck, person, vehicles, brightness,` **`pedestrian`** |
| `data/processed/hourly_avg.csv` | camera × is_weekend × hour | `camera, is_weekend, hour, car, motorcycle, bus, truck, person, vehicles,` **`pedestrian`** |
| `data/processed/frames_clean.csv` | usable image (60,144) | everything from frame_counts + `usable, date, hour, is_weekend` |
| `data/processed/quality_report.csv` | cleaning rule | frames removed per rule, % |
| `data/processed/coverage.csv` | camera | images per day (shows the Thu 27 outage) |
| `data/processed/yolo_accuracy.csv` | group × class | YOLO vs hand counts, **correction_factor** |
| `data/processed/manual_count.csv`, `yolo_vs_manual.csv` | hand-counted image | the 22 hand counts and YOLO's numbers for the same images |
| `data/raw/frame_counts.csv` | image (61,319) | YOLO counts + image quality per image, **`n_pedestrian, dhash`** |
| `data/raw/cctv_info.csv` | camera | original course file, **IP addresses removed** |
| `data/external/weather_hourly.csv` | camera × hour (16,800) | `camera, time, rain_mm, temp_c, cloud_pct` |
| `data/external/air_hourly.csv` | camera × hour (16,800) | `camera, time, pm25` |
| `data/external/camera_context.csv` | camera | `n_mall, n_office, n_school, n_food, n_station, n_bus_stop, nearest_station_m,` **`n_billboard`** (counts within 500 m) |
| `data/external/osm_pois.csv` | place (11,596) | `kind, name, lat, lon`, all mapped places, if you want other radii |
| `data/external/holidays.csv` | holiday (14) | `date, name, name_th` |
| `data/samples/<camera>.jpg` | camera | one image with YOLO boxes (Tue 25 Aug, ~10:00), for the dashboard |

**Definitions**
- Counts in `hourly.csv` = **average number of objects visible per image** in that hour (about 6 images per hour).
  This is a snapshot density, not a flow (vehicles passing per hour). A fair proxy for "how many people see the spot at a time".
- `vehicles` = car + motorcycle + bus + truck. `person` = all people YOLO sees, **including motorcycle riders**.
  `pedestrian` = person minus riders (a person whose box overlaps a motorcycle/bicycle box by ≥ 30%).
  **Use `pedestrian` for people on foot**; adding `person` to `motorcycle` counts every rider twice.
- `hourly_avg.csv` = mean of the daily `hourly.csv` values over the days available (5 weekdays, 2 weekend days).
- `is_weekend` = Saturday/Sunday. No public holiday falls in 25–31 Aug 2026, so weekdays are normal weekdays.
- Counts were capped per camera at the 99.5th percentile (removes a few detector glitches).

## 3. How it was made
1. **YOLO** (`scripts/yolo_count.py`): yolo11l (COCO-trained, no fine-tuning), conf 0.25, imgsz 640,
   classes person/bicycle/car/motorcycle/bus/truck, on an RTX 4060 (13 min). Images are small (352 × 288).
2. **Cleaning** (`scripts/clean.py`), thresholds chosen by looking at the images (`docs/qa/*.jpg`):

   | Rule | Frames | % | Notes |
   |---|---|---|---|
   | flat (contrast < 12) | 508 | 0.83 | 504 all-white blank frames (mostly 07:20–08:45) + corrupted grey frames |
   | blurry (sharpness < 100) | 619 | 1.01 | fog / rain on the lens / glare; overlaps with the blank frames |
   | frozen (same 256-bit dhash ≥ 3 frames in a row) | 552 | 0.90 | e.g. camera 150 showed "Wed 19:41" all Thursday |
   | dark (brightness < 15) | 0 | 0 | darkest real frame is 29: Bangkok streets are lit at night |
   | read error / no timestamp / outside 06–21 / duplicate | 0 | 0 | |
   | **removed in total** | **1,175** | **1.92** | rules overlap, so the % do not add up |

3. **Scraping** (`scripts/scrape.py`): see `docs/sources.md` (Open-Meteo, OpenStreetMap, Wikipedia).
4. **YOLO accuracy** (`scripts/yolo_accuracy.py`): see `docs/yolo_accuracy.md`.

## 4. Known data issues (please read before analysing)
1. **Thu 27 Aug, 06:00–08:59 is missing for almost all cameras** (18 / 87 / 114 images per hour instead of ~590).
   Weekday 6–9 h averages therefore use 4 days, not 5. Your stability check (Tue–Thu vs Fri/Mon) has no Thursday morning.
2. **Hour 21 has only one image per camera per day** (21:00 itself; recording stops then). Hour-21 values are noisy:
   treat 21:00 as a single snapshot or drop it.
3. **Nearby cameras:** 26 camera pairs are within ~150 m of each other, often the same intersection seen in opposite
   directions (136/137, 411/412, 70/1361, 233/1063, 224/225, 603/604 …). They are separate cameras on purpose
   (a billboard faces one direction), but for "best **site**" rankings or clustering, consider that they are the same place.
4. **Camera names:** built from the English columns, with Thai where the English was junk (e.g. 913/915/938/939, 1589).
   Four English names were wrong (contradicted the Thai name and the coordinates) and were fixed:
   1188, 572, 432, 619. `name_th` has the original Thai name if you need it.
5. **Weather is coarse:** only **9 different weather series** for 100 cameras (~10 km model grid). The model rain has
   lots of drizzle: 53% of hours > 0 mm. **Use `rain_mm >= 0.5` as a "rain hour"** (24% of hours); ≥ 2 mm is heavy (6%).
6. **OpenStreetMap counts what volunteers mapped**, not everything that exists: tourist areas (Bang Lamphu 254 food
   places within 500 m) are mapped much better than local ones (Wongwian Yai 21). `n_billboard` is almost always 0
   (only 7 billboards mapped), so it is not useful.
7. **PM2.5** is low in this rainy week (median 4.6 µg/m³, max 45).

## 5. YOLO accuracy: what to do with it
Hand counts of 22 random images (12 day, 10 dark/rain), whole frame, counted without seeing YOLO:

| | car | motorcycle | bus | truck | all vehicles |
|---|---|---|---|---|---|
| YOLO as % of hand count | **103%** | **28%** (day 32%, dark/rain 22%) | 78% (only 9 buses) | 767% (23 vs 3) | 87% |
| correction factor (hand / YOLO) | 0.97 | **3.53** | 1.29 | 0.13 | 1.15 |

Suggestions (your call):
- **Cars:** use as is.
- **Motorcycles:** multiply by ~3.5 if motorcycle riders matter for the score (they are a big Bangkok audience).
  It is an estimate from 22 images, so show the ranking **with and without** the correction (a robustness check).
- **Trucks:** YOLO labels vans/minibuses and some cars as "truck", so use **car + truck together** ("4-wheel vehicles").
- **Buses:** too few in the sample to judge.
- Night: car counts stay accurate in dark/rain; motorcycles get worse (22%).

```python
h["motorcycle_adj"] = h["motorcycle"] * 3.53     # from data/processed/yolo_accuracy.csv
h["four_wheel"] = h["car"] + h["truck"]
```

## 6. How to join the files
```python
import pandas as pd
h = pd.read_csv("data/processed/hourly.csv", parse_dates=["date"])
cams = pd.read_csv("data/processed/cameras.csv")
ctx = pd.read_csv("data/external/camera_context.csv")
w = pd.read_csv("data/external/weather_hourly.csv", parse_dates=["time"])
air = pd.read_csv("data/external/air_hourly.csv", parse_dates=["time"])

h["time"] = h["date"] + pd.to_timedelta(h["hour"], unit="h")    # hourly.csv has date + hour, weather has one `time`
df = (h.merge(w, on=["camera", "time"], how="left")
       .merge(air, on=["camera", "time"], how="left")
       .merge(ctx, on="camera", how="left")
       .merge(cams[["camera", "name", "lat", "lon"]], on="camera", how="left"))
df["rain_hour"] = df["rain_mm"] >= 0.5
```
- `camera` is a number in every CSV. `analysis.py` turns it into text (`astype(str)`): if you do that on one side,
  do it on **both** sides, or `merge` fails / `isin` silently matches nothing.
- Weather `time` is local Bangkok time, the same as the image timestamps.

## 7. Who does what
- **Clustering (KMeans), scoring, ranking, stability and insights are Person 3's part** (TASKS.md, `scripts/analysis.py`,
  which already has KMeans). I deliver clean data and can answer questions about it.
- Ideas for KMeans features per camera, if useful: the **shape** of the weekday hourly profile (each camera's 16 hourly
  values divided by its own mean), the vehicle mix (car / motorcycle / bus shares, pedestrian share), the weekend ÷ weekday
  ratio, and the OSM context (`log1p` of the counts). Standardise first, pick k with the silhouette score,
  and remember the nearby camera pairs (issue 3).
- Quick look at the data (mean vehicles per image, all cameras): weekdays peak at **07–08 h (8.7)** and **16–17 h (9.3)**;
  weekends are much lower in the morning (06 h: 3.5 vs 6.6) and similar at midday.
- `analysis.py` ran on the real data but crashes on Windows when writing `docs/insights.md` (UnicodeEncodeError on "≥"):
  add `encoding="utf-8"` when writing, or run with `PYTHONUTF8=1`.
- Please use **PM2.5 and holidays** somewhere, even small (e.g. PM2.5 by hour; "no holiday in the study week"):
  the brief rewards sources that are *used* in the analysis.

## 8. Re-run everything
```bash
python scripts/yolo_count.py --run    # only if images are in data/raw/images (not in git); ~13 min on a GPU
python main.py clean                  # -> data/processed/*
python main.py scrape                 # -> data/external/* (uses the saved raw responses in data/external/raw/)
python scripts/yolo_accuracy.py       # -> yolo_accuracy.csv
```

More detail: `docs/sources.md` (scraping), `docs/yolo_accuracy.md` (accuracy), `docs/qa/` (example images for each rule).
