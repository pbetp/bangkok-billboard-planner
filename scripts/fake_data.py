"""Fake RAW data with the real schema, so persons 2-4 can start before YOLO (person 1) finishes.
Writes data/raw/frame_counts_FAKE.csv + cctv_info_FAKE.csv and fake scraped files in data/external/.
main.py uses the *_FAKE files only when the real ones don't exist yet.
"""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW, E = ROOT / "data" / "raw", ROOT / "data" / "external"
RAW.mkdir(parents=True, exist_ok=True); E.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(0)

if (RAW / "cctv_info.csv").exists():      # real camera list from the course Drive: fake counts, real places
    cams = pd.read_csv(RAW / "cctv_info.csv")
else:
    cams = pd.DataFrame({"camera_id": [f"CAM{i:03d}" for i in range(100)],
                         "location": [f"Fake camera {i}" for i in range(100)],
                         "latitude": 13.75 + rng.normal(0, 0.05, 100),
                         "longitude": 100.53 + rng.normal(0, 0.06, 100)})
    cams.to_csv(RAW / "cctv_info_FAKE.csv", index=False)
cams["camera_id"] = cams.camera_id.astype(str)

kind = rng.integers(0, 3, 100); base = rng.gamma(3, 4, 100)
rows = []
for ci, c in enumerate(cams.camera_id):
    for t in pd.date_range("2026-08-25 06:00", "2026-08-31 21:50", freq="10min"):
        if not 6 <= t.hour <= 21:
            continue
        h = t.hour + t.minute / 60
        shape = {0: np.exp(-((h - 8) ** 2) / 4), 1: np.exp(-((h - 17.5) ** 2) / 5), 2: 0.7}[kind[ci]]
        lvl = base[ci] * (0.4 + shape) * (0.8 if t.dayofweek >= 5 else 1.0)
        bright = max(5, 150 - abs(h - 13) * 10 + rng.normal(0, 10))
        rows.append(dict(path=f"{c}/{t:%Y%m%d_%H%M%S}.jpg", camera=c, file=f"{t:%Y%m%d_%H%M%S}.jpg", timestamp=t,
                         read_error=False, brightness=bright, contrast=rng.uniform(4, 60),
                         sharpness=rng.uniform(10, 400), ahash=hex(rng.integers(0, 2**40)), h=288, w=352,
                         n_person=rng.poisson(lvl * 0.2), n_bicycle=rng.poisson(0.2), n_car=rng.poisson(lvl),
                         n_motorcycle=rng.poisson(lvl * 0.3), n_bus=rng.poisson(lvl * 0.05),
                         n_truck=rng.poisson(lvl * 0.15), mean_conf=rng.uniform(0.3, 0.8)))
pd.DataFrame(rows).to_csv(RAW / "frame_counts_FAKE.csv", index=False)

t = pd.date_range("2026-08-25 00:00", "2026-08-31 23:00", freq="h")
w = pd.DataFrame([(c, x) for c in cams.camera_id for x in t], columns=["camera", "time"])
w["rain_mm"] = rng.choice([0, 0, 0, 0, 0.5, 3], len(w)); w["temp_c"] = 29 + rng.normal(0, 2, len(w))
w["cloud_pct"] = rng.integers(0, 100, len(w))
if not (E / "weather_hourly.csv").exists():
    w.to_csv(E / "weather_hourly.csv", index=False)
    a = w[["camera", "time"]].copy(); a["pm25"] = 15 + rng.normal(0, 4, len(a)); a.to_csv(E / "air_hourly.csv", index=False)
    pd.DataFrame({"camera": cams.camera_id, "n_mall": rng.poisson(1, 100), "n_office": rng.poisson(3, 100),
                  "n_school": rng.poisson(2, 100), "n_food": rng.poisson(10, 100), "n_station": rng.poisson(0.5, 100),
                  "n_bus_stop": rng.poisson(3, 100), "nearest_station_m": rng.uniform(100, 4000, 100)}
                 ).to_csv(E / "camera_context.csv", index=False)
print(f"fake raw data: {len(rows)} frames, 100 cameras -> {RAW}")
